# Qwen4-35B-A3B on one DGX Spark

### v1.1: [uncensored](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-NVFP4) by default, the original NVFP4 and Qwen's FP8 one line away, faster prefill

One box, one model, three commands. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active,
text + image + video in), served as shipped. Drafts come from RadixArk's 5-layer
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter. Pick the checkpoint with the `model:` line
in `recipe.yaml`:

| `model:` | size | |
|---|---|---|
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` (default) | 47G | RadixArk's NVFP4 with [benthecarman](https://huggingface.co/benthecarman)'s uncensoring merged into 100 attention tensors |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 47G | the original: NVFP4 experts, FP8 n-gram table, everything else bf16 |
| `Qwen/Qwen4-35B-A3B-FP8` | 60G | Qwen's own FP8 weights |

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-recipe && cd qwen4-35B-A3B-recipe
./run.sh        # downloads ~48G on first run (FP8: ~61G), then serves an OpenAI-compatible API on :8000
./stop.sh
```

`./view.sh` follows the live log. Everything is set in `recipe.yaml`.

## What is in the image

`myllmbox/qwen4-35b-a3b-vllm:v1.1` (`sha256:1165ebc90b8e0b4aadcf381649a51fc00723a58168e7f31b7bd1373b69ee9e6b`) — vLLM main `f247de72b` (`vllm/vllm-openai:qwen4`) plus:

1. **DFlash2 on Qwen4**: the hidden-state taps the drafter reads (layers 19, 23, 27, 31, 35, the attention input after the
   hyper-connection mix — the same point SGLang's Qwen4 support taps). Stock vLLM allows only MTP and n-gram drafting for Qwen4.
2. **NVFP4 KV cache on GB10**: FlashInfer's NVFP4 attention kernel built for SM121 (upstream ships it for SM120 only).
3. **Draft depth per request**: each request starts at 7 draft tokens and moves between 2 and 7 by its recent acceptance —
   code stays at 7, free prose settles near 3. Faster than a fixed 7 on code and prose, equal on mixed text and JSON.
4. **The drafter scores its candidates with an NVFP4 copy of the output head**, made at load (0.27 GB instead of 1 GB read per
   step). The model verifies every draft with the shipped bf16 head, so the text is the model's own.
5. **GEMM plans tuned on GB10** for Qwen4's bf16 layers and the drafter (vLLM ships plans for other shapes).
6. **The fused hyper-connection kernel on GB10** (upstream enables it on SM90/SM100 only): 7–8 % faster prefill.

## Measured

One DGX Spark, image v1.1, the shipped `recipe.yaml` (uncensored NVFP4). The original RadixArk NVFP4 runs at the same speed
(greedy A/B on the same box: 118 vs 116 tok/s on code, 56 vs 56 on prose).

| | v1.1 |
|---|---|
| thinking-on request (pasture + fish), c=1: thinking / answer / peak | 74 / 121 / 160 tok/s |
| max context per request | 300,000 tokens (model: 1,048,576) |
| KV pool | 5,587,500 tokens (NVFP4) |
| prefill, 128k-token prompt | 6,311 tok/s |
| first token, 1k prompt | 0.29 s |
| same long prompt again (prefix cache) | 0.28 s first token at 128k, 0.21 s at 262k |
| code planted in a 30k context, read back | right from a fresh and from a cached context (0.30 s first token cached) |

**Throughput** (tok/s; thinking off, every stream kept busy, 100-s window after a 20-s warm-up)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 132 | 211 | 313 | 394 | 451 | 577 | 680 |
| mixed | 114 | 185 | 276 | 362 | 421 | 548 | 635 |
| structured (JSON) | 100 | 160 | 249 | 326 | 382 | 499 | 588 |
| prose | 57 | 95 | 152 | 203 | 244 | 310 | 373 |

Prose is the slowest: no drafter predicts free storytelling well at the model's default temperature (about 1.9 tokens per
step, against 5.3 on code).

**Qwen FP8** (`model: Qwen/Qwen4-35B-A3B-FP8`, same settings): 97 tok/s on code and 49 on prose at c=1 (greedy), 3.8M-token
KV pool, prefill ~10 % slower than NVFP4.

## Tuning

- **Thinking**: on by default (`reasoning_effort: high`). Per request: `"chat_template_kwargs": {"reasoning_effort": "low"}`
  or `"off"`.
- **Longer context**: raise `max-model-len` (the model's window is 1,048,576). Each 300k-token request needs ~2.4 GB of KV.
- **Fixed draft depth**: `MBX_DEPTH_MODE: "off"` drafts 7 every step.
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` (needs sudo, shows what it runs first): without it the
  kernel's page compactor stalls a Spark serve for 4–5 s every ~37 s.

## Credits

[Qwen](https://huggingface.co/Qwen) (the model) · [RadixArk](https://huggingface.co/RadixArk) (the NVFP4 checkpoint and
the DFlash2 drafter) · [vLLM](https://github.com/vllm-project/vllm) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
