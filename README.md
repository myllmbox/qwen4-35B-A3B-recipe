# Qwen4-35B-A3B on one DGX Spark

### v1.4: [NVIDIA's FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) by default with the original BF16 n-gram table, the other checkpoints one line away

One box, one model, three commands. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active,
text + image + video in), served as shipped. Drafts come from RadixArk's 5-layer
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter. Pick the checkpoint with the `model:` line
in `recipe.yaml`:

| `model:` | size | |
|---|---|---|
| `nvidia/Qwen4-35B-A3B-FP4-Local` (default) | 33G | NVIDIA ModelOpt mixed precision: MXFP8 attention/shared/lm_head/vision + NVFP4 experts (the original BF16 n-gram table below replaces its NVFP4 one) |
| `nvidia/Qwen4-35B-A3B-NVFP4` | 47G | NVIDIA's ModelOpt NVFP4 checkpoint (2026-12-14): same layout and speed as RadixArk's |
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` | 47G | RadixArk's NVFP4 with [benthecarman](https://huggingface.co/benthecarman)'s uncensoring merged into 100 attention tensors |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 47G | the original: NVFP4 experts, FP8 n-gram table, everything else bf16 |
| `Qwen/Qwen4-35B-A3B-FP8` | 60G | Qwen's own FP8 weights |

The default **FP4-Local** path in this image: MXFP8 linears on Marlin, CSF expert scales kept compressed, vision tower as
shipped, BF16 n-gram table (`ple_model: Qwen/Qwen4-35B-A3B`). On c=1 it beats the NVFP4 layout (code-ts 188 vs 143 tok/s,
33.8 vs 26.5 steps/s at c=1 mixed; KV 3.65M tokens vs 3.03M).

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-recipe && cd qwen4-35B-A3B-recipe
./run.sh        # downloads ~76G on first run (FP4-Local ~33G + the BF16 n-gram table ~42G + 0.8G drafter), then serves an OpenAI-compatible API on :8000
./stop.sh
```

`./view.sh` follows the live log. Everything is set in `recipe.yaml`.

## What is in the image

`myllmbox/qwen4-35b-a3b-vllm:v1.4` (`sha256:7430bf165d80f82c5ccdb7b526b3578081c352f82390c5667f0a1fc9edb43412`) — vLLM main `f247de72b` (`vllm/vllm-openai:qwen4`) with our Qwen4/GB10 patches
(drafting support and tuning, NVFP4 KV cache, tuned kernels, loading, FP4-Local MXFP8 lm_head + checkpoint support,
prefill/decode optimizations). The details are compiled into the image and not published.

## Measured

One DGX Spark, image v1.4, the shipped `recipe.yaml` (NVIDIA FP4-Local + original BF16 n-gram table):

| | v1.4 |
|---|---|
| code (TypeScript), c=1 | **188 tok/s** (acc 5.78, 32.6 steps/s) — v1.3 NVFP4: 143 (acc 5.45, 26.2 steps/s) |
| mixed, c=1 | **132–149 tok/s** (acc 3.9–4.6, 33.8 steps/s; run variance) — v1.3: 119 |
| decode profile | 36.8 ms/step (MXFP8 Marlin 16 ms, CSF experts 14 ms, HC up/down 4 ms) — 53.1 ms with FlashInferCutlass MXFP8 |
| KV pool (BF16 n-gram table) | **3,651,428 tokens** (v1.3: 3,032,565) |
| smoke (riddle, thinking on) | PASS · 107 gen tok/s · 705 tokens |

The full ladder below was measured on the v1.3 NVFP4 layout (same image family, v1.3 card; the v1.4 FP4-Local full ladder
has not been re-run yet — c=1 is ~30 % faster on code):

| | v1.3 |
|---|---|
| thinking-on request (pasture + fish), c=1: thinking / answer / peak | 75 / 124 / 165 tok/s |
| max context per request | 300,000 tokens (model: 1,048,576) |
| KV pool | 3,032,565 tokens (BF16 n-gram table; 10.1× 300k requests · 5,562,828 with the checkpoint's FP8 table) |
| prefill, 128k-token prompt | 6,438 tok/s |
| first token, 1k prompt | 0.24 s |
| same long prompt again (prefix cache) | 0.23 s first token at 128k, 0.17 s at 262k |
| code planted in a 30k context, read back | right from a fresh and from a cached context (0.26 s first token cached) |

**Throughput** (tok/s; thinking off, every stream kept busy, 100-s window after a 20-s warm-up)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 143 | 212 | 319 | 417 | 473 | 592 | 696 |
| mixed | 119 | 177 | 301 | 399 | 434 | 559 | 658 |
| structured (JSON) | 102 | 164 | 269 | 339 | 404 | 505 | 584 |
| prose | 60 | 100 | 163 | 220 | 259 | 323 | 387 |

Prose is the slowest: no drafter predicts free storytelling well at the model's default temperature (about 1.9 tokens per
step, against 5.3 on code).

**Qwen FP8** (`model: Qwen/Qwen4-35B-A3B-FP8`, same settings): 97 tok/s on code and 49 on prose at c=1 (greedy), 3.8M-token
KV pool, prefill ~10 % slower than NVFP4.

## Tuning

- **Thinking**: on by default (`reasoning_effort: high`). Per request: `"chat_template_kwargs": {"reasoning_effort": "low"}`
  or `"off"`.
- **Longer context**: raise `max-model-len` (the model's window is 1,048,576). Each 300k-token request needs ~2.4 GB of KV.
- **Fixed draft depth**: `MBX_DEPTH_MODE: "off"` drafts 7 every step.
- **BF16 n-gram table**: `ple_model:` (env `MBX_PLE_BF16`) serves the original BF16 table from `Qwen/Qwen4-35B-A3B` instead of
  the checkpoint's n-gram table (FP4-Local ships NVFP4, RadixArk FP8; ~42G download, +20G device memory → smaller KV pool).
  Set `ple_model:` empty to fall back to the checkpoint's table. To keep the (BF16) table off the GPU, set `engram-config`
  to `{"disk_offload": true}` (rows read from the checkpoint files) or `{"cpu_offload": true}` (pinned host).
- **FP4-Local specifics**: `kernel-config` puts MXFP8 linears on Marlin (b12x is the same speed but 22 % smaller KV);
  `MBX_MARLIN_CSF: "1"` keeps the experts' compressed scales; `MBX_CSF_VISUAL_BF16: "0"` keeps the vision tower as shipped;
  `MBX_DFLASH_DRAFT_HEAD: "off"` (the target lm_head is already MXFP8). For the NVFP4 checkpoints set
  `MBX_DFLASH_DRAFT_HEAD: nvfp4`. `expandable_segments` is off (torch 2.14 GB10 vision-profile OOM on FP4-Local).
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` (needs sudo, shows what it runs first): without it the
  kernel's page compactor stalls a Spark serve for 4–5 s every ~37 s.

## Credits

[Qwen](https://huggingface.co/Qwen) (the model) · [RadixArk](https://huggingface.co/RadixArk) (the NVFP4 checkpoint and
the DFlash2 drafter) · [vLLM](https://github.com/vllm-project/vllm) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
