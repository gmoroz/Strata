# Loop4-HC bridge development

This page describes the CUDA support for [Loop4-HC v3.0 Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) in `strata-q4-lite`.

## Choose a mode

Keep the released FP32 safetensors and its JSON next to each other, with the same base name. For example, to generate from a prompt already encoded as comma-separated token IDs:

```sh
strata-q4-lite --model "$MODEL" --ple-gguf "$PLE" --ple-io direct --max-ctx 4096 \
  --loop-adapter "$SIDECAR" --loop-passes 3 --ids-file "$PROMPT_IDS" --gen 32
```

Prompt-Split is the default. It runs the extra prompt passes from the anchor without bridges to fill their separate caches, then sends pass 0 to the coda. Generated tokens use all passes and bridges. Add `--loop4hc-mode uniform` to use bridges for prompt tokens too; `--loop4hc-mode prompt-split` selects the default explicitly. In the server JSON config, set `qwen4_loop_mode` to `uniform` or `prompt-split` alongside `qwen4_loop`.

The startup log lists the mode, pass count, core range, and mixer layers. Use `--loop-passes 1` to validate the sidecar without enabling the bridges or adding caches. The CUDA engine verifies the release checkpoint against its pinned SHA-256. It identifies Loop4-HC by the tensor header, not by the file name.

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

The comparison criterion and relative-error denominator are defined in [`loop4hc_test_util.hpp`](../engine/tests/q4lite/loop4hc_test_util.hpp). The tests print maximum absolute and relative errors. The workspace and mixer tests cover batches of one through five rows; the mixer test covers all configured layers and one to three history states. The forward test also checks the Uniform T=3 schedule with the release weights and deterministic stand-ins for the base layers.

To measure the workspace and mixer calls on these weights, run `"$BUILD/loop4hc_bench" "$REF/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors" "$REF/loop4hc_v30_qwen4_35b_zero_lora_fp32.json" 9f0f2f9bed59464da6517f306fb074369ce13741924af9cb97b3595462e99214 "$BUILD-reference.safetensors"`. It uses CUDA events after warmup and reports milliseconds per call for one, two, and four rows with the maximum history.

## Sidecar and bridges

The supported sidecar is the v3.0 zero-LoRA FP32 safetensors file with its JSON configuration. The loader checks a caller-supplied trusted SHA-256, configuration and dimensions, tensor names, shapes, FP32 dtype, offsets and complete non-overlapping payload. It rejects missing or unexpected tensors and preserves the previously loaded checkpoint on failure. The standalone test defaults to the expected hash of this release; pass `LOOP4HC_SHA256` at CMake configuration to use another trusted hash.

Both bridges take FP32 rows laid out as `[token, HC stream, hidden]`, with previous passes ordered oldest first. They RMS-match the history to the current anchor per stream, calculate query/key depth attention and softmax over candidates, then apply a low-rank correction and folded pass/remaining gates. Workspace entry projects the concatenated normalized mixed state and anchor. The cross-pass mixer projects only the normalized mixed state, using the history of the same layer. The caller uploads the weights and folded gates, supplies device scratch, and keeps all buffers alive until the CUDA stream completes.

For batches of up to four rows, depth attention uses separate kernels for candidate RMS statistics, query projection, key projection against the query, and softmax mixing. The runtime keeps a transposed copy of each key matrix for coalesced reads in this path. Larger batches use the original per-stream attention kernel. The fast path changes the order of floating-point sums; both paths are checked against the same reference tolerance.

The implemented inference path keeps the anchor candidate: `drop_anchor_slot` in the training module is not implemented. The separate `LoopCD-Hidden` path is not implemented. This sidecar has zero LoRA ranks; nonzero LoRA sidecars are rejected.

## Other loop adapters

Strata's `strata_dual_coda_loop_v1` uses a different checkpoint and a per-layer mixer against one previous core output, with LoRA on extra core passes and coda. The Titus `alesha-v3` adapter also has a different format and its own single-previous-state bridge. Neither format is interchangeable with Loop4-HC's multiple same-layer history states and depth attention. See [Strata's loop adapter](LOOPED_ADAPTER.md) for its own status.

## Forward pass

With bridges enabled, each extra core pass starts with a workspace bridge that reads the prelude output and all earlier core exits. After each mixer layer, the bridge reads the earlier outputs of that same layer. Each pass has separate attention KV, indexer and GDN state. The coda runs once on the selected core output.
