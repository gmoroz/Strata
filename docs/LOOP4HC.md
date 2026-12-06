# Loop4-HC bridge development

This page is for developers testing the CUDA bridge for [Loop4-HC v3.0 Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B). The loader and bridges are standalone: they are **not connected to the engine forward pass**, and cannot yet serve the adapter.

## Run the bridge tests

You need a CUDA toolkit, a compatible NVIDIA GPU, CMake, Ninja, `uv`, the reference `layers.py`, and the FP32 safetensors and JSON from the adapter. Put these reference files in `REF` with the layout below. The test does not load the base model.

```text
REF/
  loop4hc-exl3/loop4hc_exl3/layers.py
  loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors
  loop4hc_v30_qwen4_35b_zero_lora_fp32.json
```

Run from the source checkout. Set `ARCH` to your GPU's CUDA architecture; 120 is for the RTX 50 series. The first command installs Python dependencies into uv's environment if they are absent.

```sh
REF=/path/to/reference
BUILD=/path/to/build-loop4hc
ARCH=120
uv run --python 3.12 --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --with torch --with safetensors --with numpy \
  python -I engine/tests/q4lite/generate_loop4hc_reference.py "$REF" "$BUILD-reference.safetensors"
cmake -S engine/src/q4lite/loop4hc_tests -B "$BUILD" -G Ninja \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DLOOP4HC_WEIGHTS="$REF/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors" \
  -DLOOP4HC_JSON="$REF/loop4hc_v30_qwen4_35b_zero_lora_fp32.json" \
  -DLOOP4HC_REFERENCE="$BUILD-reference.safetensors"
cmake --build "$BUILD"
ctest --test-dir "$BUILD" -V
```

The comparison criterion and relative-error denominator are defined in [`loop4hc_test_util.hpp`](../engine/tests/q4lite/loop4hc_test_util.hpp). The tests print maximum absolute and relative errors. The mixer test covers all configured layers and one to three history states.

## Sidecar and bridges

The supported sidecar is the v3.0 zero-LoRA FP32 safetensors file with its JSON configuration. The loader checks a caller-supplied trusted SHA-256, configuration and dimensions, tensor names, shapes, FP32 dtype, offsets and complete non-overlapping payload. It rejects missing or unexpected tensors and preserves the previously loaded checkpoint on failure. The standalone test defaults to the expected hash of this release; pass `LOOP4HC_SHA256` at CMake configuration to use another trusted hash.

Both bridges take FP32 rows laid out as `[token, HC stream, hidden]`, with previous passes ordered oldest first. They RMS-match the history to the current anchor per stream, calculate query/key depth attention and softmax over candidates, then apply a low-rank correction and folded pass/remaining gates. Workspace entry projects the concatenated normalized mixed state and anchor. The cross-pass mixer projects only the normalized mixed state, using the history of the same layer. The caller uploads the weights and folded gates, supplies device scratch, and keeps all buffers alive until the CUDA stream completes.

The implemented inference path keeps the anchor candidate: `drop_anchor_slot` in the training module is not implemented. The separate `LoopCD-Hidden` path is not implemented. This sidecar has zero LoRA ranks; nonzero LoRA sidecars are rejected.

## Other loop adapters

Strata's `strata_dual_coda_loop_v1` uses a different checkpoint and a per-layer mixer against one previous core output, with LoRA on extra core passes and coda. The Titus `alesha-v3` adapter also has a different format and its own single-previous-state bridge. Neither format is interchangeable with Loop4-HC's multiple same-layer history states and depth attention. See [Strata's loop adapter](LOOPED_ADAPTER.md) for its own status.

## What remains

The `strata-q4-lite` forward pass does not load or call these bridges. Integration must keep the core-entry anchor, core outputs per previous pass, and the per-layer taps for each previous pass; call workspace at each extra core entry and mixer at the corresponding layer exit. It must also manage device memory, pass conditioning and the loop's attention state. Uniform and Prompt-Split modes are not implemented here.
