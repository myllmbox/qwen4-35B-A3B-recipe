# Qwen4-35B-A3B on one DGX Spark

### v1.3: [NVIDIA's NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) by default, the uncensored and the original RadixArk NVFP4 and Qwen's FP8 one line away, faster steps

One box, one model, three commands. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active,
text + image + video in), served as shipped. Drafts come from RadixArk's 5-layer
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter. Pick the checkpoint with the `model:` line
in `recipe.yaml`:

| `model:` | size | |
|---|---|---|
| `nvidia/Qwen4-35B-A3B-NVFP4` (default) | 47G | NVIDIA's own ModelOpt NVFP4 checkpoint (released 2026-12-14): same layout and speed as RadixArk's |
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` | 47G | RadixArk's NVFP4 with [benthecarman](https://huggingface.co/benthecarman)'s uncensoring merged into 100 attention tensors |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 47G | the original: NVFP4 experts, FP8 n-gram table, everything else bf16 |
| `Qwen/Qwen4-35B-A3B-FP8` | 60G | Qwen's own FP8 weights |

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-recipe && cd qwen4-35B-A3B-recipe
./run.sh        # downloads ~90G on first run (model ~48G + the BF16 n-gram table ~42G; FP8 model: ~61G), then serves an OpenAI-compatible API on :8000
./stop.sh
```

`./view.sh` follows the live log. Everything is set in `recipe.yaml`.

## What is in the image

`myllmbox/qwen4-35b-a3b-vllm:v1.3` (`sha256:b2c464fd722f5c441c7b8378b0af701564c072b1cbd807763f057339087c2c61`) — vLLM main `f247de72b` (`vllm/vllm-openai:qwen4`) with our Qwen4/GB10 patches
(drafting support and tuning, NVFP4 KV cache, tuned kernels, loading and prefill/decode optimizations).
The details are compiled into the image and not published.

## Measured

One DGX Spark, image v1.3, the shipped `recipe.yaml` (uncensored NVFP4 measured; NVIDIA's and RadixArk's NVFP4 checkpoints
run at the same speed — greedy A/B on the same box: ~120-121 tok/s on code, ~56-57 on prose). The sheet below was measured
with the checkpoint's FP8 n-gram table; the default now uses the original BF16 table (same speed or faster in greedy A/B —
see the KV pool row for its memory cost).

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
  the checkpoint's FP8 one (~42G download, +20G device memory → smaller KV pool). Set `ple_model:` empty to fall back to the
  checkpoint's table. To keep the (BF16) table off the GPU, set `engram-config` to `{"disk_offload": true}` (rows read from
  the checkpoint files) or `{"cpu_offload": true}` (pinned host).
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` (needs sudo, shows what it runs first): without it the
  kernel's page compactor stalls a Spark serve for 4–5 s every ~37 s.

## Credits

[Qwen](https://huggingface.co/Qwen) (the model) · [RadixArk](https://huggingface.co/RadixArk) (the NVFP4 checkpoint and
the DFlash2 drafter) · [vLLM](https://github.com/vllm-project/vllm) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
