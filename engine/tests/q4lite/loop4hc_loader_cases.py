"""Run the engine loader against the release checkpoint and corrupted copies."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


BIAS = "workspace_entry.anchor_logit_bias"


def run_loader(executable: Path, weights: Path, config: Path, sha256: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(executable), str(weights), str(config), sha256],
        capture_output=True, text=True, timeout=30, check=False,
    )


def with_header(header: dict, payload: bytes) -> bytes:
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return len(encoded).to_bytes(8, "little") + encoded + payload


def assert_rejected(run: subprocess.CompletedProcess[str], diagnostic: str) -> None:
    assert run.returncode == 1 and diagnostic in run.stderr, run
    print(run.stderr.strip())


def test_loader_release_accepts(executable: Path, weights: Path, config: Path, release_sha256: str) -> None:
    run = run_loader(executable, weights, config, release_sha256)
    assert run.returncode == 0, run
    print(run.stdout.strip())


def test_loader_bad_checkpoint_rejects(executable: Path, weights: Path, config: Path, release_sha256: str, temporary: Path) -> None:
    checkpoint = weights.read_bytes()
    start = 8 + int.from_bytes(checkpoint[:8], "little")
    header = json.loads(checkpoint[8:start])
    payload = checkpoint[start:]
    altered = temporary / "altered.safetensors"

    altered.write_bytes(checkpoint[:-1] + bytes([checkpoint[-1] ^ 1]))
    run = run_loader(executable, altered, config, release_sha256)
    assert_rejected(run, "SHA-256 mismatch")

    bias_start, bias_end = header[BIAS]["data_offsets"]
    bias_size = bias_end - bias_start
    missing = {}
    for name, tensor in header.items():
        if name == BIAS:
            continue
        if name != "__metadata__" and tensor["data_offsets"][0] >= bias_end:
            offsets = [offset - bias_size for offset in tensor["data_offsets"]]
            tensor = {**tensor, "data_offsets": offsets}
        missing[name] = tensor
    missing_payload = payload[:bias_start] + payload[bias_end:]
    appended = {**header[BIAS], "data_offsets": [len(payload), len(payload) + bias_size]}
    extra = {**header, "unexpected": appended}
    extra_payload = payload + payload[bias_start:bias_end]
    wrong_shape = {**header, BIAS: {**header[BIAS], "shape": [1, 4]}}
    wrong_dtype = {**header, BIAS: {**header[BIAS], "dtype": "I32"}}
    out_of_bounds = {**header, BIAS: appended}
    for variant, variant_payload, diagnostic in (
        (missing, missing_payload, f"missing tensor {BIAS}"),
        (extra, extra_payload, "unexpected tensor unexpected"),
        (wrong_shape, payload, f"wrong shape for {BIAS}"),
        (wrong_dtype, payload, f"expected F32 for {BIAS}"),
        (out_of_bounds, payload, f"invalid data_offsets for {BIAS}"),
    ):
        contents = with_header(variant, variant_payload)
        altered.write_bytes(contents)
        # A fresh digest isolates schema validation from the integrity gate.
        run = run_loader(executable, altered, config, hashlib.sha256(contents).hexdigest())
        assert_rejected(run, diagnostic)


def test_loader_bad_json_rejects(executable: Path, weights: Path, config: Path, release_sha256: str, temporary: Path) -> None:
    altered = temporary / "altered.json"
    original = config.read_text(encoding="utf-8")
    metadata = json.loads(original)
    metadata["lora_rank"] = 1
    for contents, diagnostic in (
        (json.dumps(metadata), "unsupported lora_rank"),
        ('{"version":"duplicate",' + original.lstrip()[1:], "duplicate key version"),
        (original + "null", "trailing content"),
        (json.dumps({**metadata, "rms_eps": "invalid"}).replace('"invalid"', "1e+"), "invalid number"),
    ):
        altered.write_text(contents, encoding="utf-8")
        run = run_loader(executable, weights, altered, release_sha256)
        assert_rejected(run, diagnostic)


def main() -> None:
    """Use checkout-independent fixture paths and keep corruptions in the test build directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()

    release = (args.executable, args.weights, args.config, args.sha256)
    test_loader_release_accepts(*release)
    with tempfile.TemporaryDirectory(prefix="loop4hc-", dir=Path.cwd()) as directory:
        temporary = Path(directory)
        test_loader_bad_checkpoint_rejects(*release, temporary)
        test_loader_bad_json_rejects(*release, temporary)


if __name__ == "__main__":
    main()
