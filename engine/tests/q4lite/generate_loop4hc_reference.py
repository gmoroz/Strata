#!/usr/bin/env python3
"""Generate CPU reference vectors from the original Loop4-HC bridge modules.

Run with the reference directory and an output path:
    uv run --python 3.12 --index https://download.pytorch.org/whl/cpu \
      --index-strategy unsafe-best-match --with torch --with safetensors \
      --with numpy python -I engine/tests/q4lite/generate_loop4hc_reference.py \
      /tmp/loop4hc-ref /path/to/reference.safetensors
"""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


SEED = 72417
SIDECAR = "loop4hc_v30_qwen4_35b_zero_lora_fp32"


def main() -> None:
    """Write deterministic inputs and outputs for each bridge to the requested file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    layer_path = args.reference_dir / "loop4hc-exl3/loop4hc_exl3/layers.py"
    spec = importlib.util.spec_from_file_location("loop4hc_reference_layers", layer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load reference module {layer_path}")
    layers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layers)

    config = json.loads((args.reference_dir / f"{SIDECAR}.json").read_text())
    tensors = load_file(args.reference_dir / f"{SIDECAR}.safetensors", device="cpu")
    count = config["hc_count"] * config["hidden_size"]
    anchor = torch.randn(2, count, dtype=torch.float32)
    previous = [torch.randn_like(anchor), torch.randn_like(anchor)]
    vectors = {"anchor": anchor, "previous.0": previous[0], "previous.1": previous[1]}
    common = {
        "hc_count": config["hc_count"],
        "hidden_size": config["hidden_size"],
        "query_dim": config["query_dim"],
        "num_candidates": len(previous) + 1,
        "eps": config["rms_eps"],
    }
    device = torch.device("cpu")
    with torch.no_grad():
        entry = layers.Loop4HCPreFoldedWorkspaceEntry(rank=config["entry_rank"], **common)
        entry.load_from_ckpt(tensors, p_idx=1, rem_idx=0, dev=device)
        for count_previous in range(len(previous) + 1):
            vectors[f"entry.{count_previous}"] = entry(anchor, previous[:count_previous]).contiguous()

        last = torch.randn_like(anchor)
        last[:, :config["hidden_size"]] = 0
        last[:, config["hidden_size"]:2 * config["hidden_size"]] *= 1e-4
        vectors["previous.2"] = last
        full_history = [*previous, last]
        extended_entry = layers.Loop4HCPreFoldedWorkspaceEntry(
            **{**common, "num_candidates": len(full_history) + 1}, rank=config["entry_rank"],
        )
        for pass_index, remaining, count_previous in ((0, 1, 1), (2, 0, 3)):
            extended_entry.load_from_ckpt(tensors, p_idx=pass_index, rem_idx=remaining, dev=device)
            output = extended_entry(anchor, full_history[:count_previous])
            vectors[f"entry.{pass_index}.{remaining}.{count_previous}"] = output.contiguous()

        for layer in config["mixer_layers"]:
            mixer = layers.Loop4HCPreFoldedCrossPassMixer(
                **{**common, "num_candidates": len(full_history) + 1}, rank=config["mixer_rank"],
            )
            mixer.load_from_ckpt(tensors, layer_id=layer, p_idx=1, rem_idx=0, dev=device)
            for count_previous in range(1, len(full_history) + 1):
                vectors[f"mixer.{layer}.{count_previous}"] = mixer(
                    anchor, full_history[:count_previous],
                ).contiguous()
    save_file(vectors, args.output, metadata={"reference": f"seed={SEED},p_idx=1,rem_idx=0"})


if __name__ == "__main__":
    main()
