# Qwen4-35B-A3B on one DGX Spark

### v1: RadixArk's [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) checkpoint + the [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter on vLLM — 135 tok/s on code at one request, 300,000-token context, 5,589,473-token KV pool

One box, one model, three commands. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active,
text + image + video in) as quantized by [RadixArk](https://huggingface.co/RadixArk): NVFP4 experts, FP8 n-gram table,
everything else bf16 — served as shipped. Drafts come from RadixArk's 5-layer DFlash2 block drafter.

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-recipe && cd qwen4-35B-A3B-recipe
./run.sh        # downloads ~48G on first run, then serves an OpenAI-compatible API on :8000
./stop.sh
```

`./view.sh` follows the live log. Everything is set in `recipe.yaml`.

## What is in the image

`myllmbox/qwen4-35b-a3b-vllm:v1` (`sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34`) — vLLM main `f247de72b` (`vllm/vllm-openai:qwen4`) plus:

1. **DFlash2 on Qwen4**: the hidden-state taps the drafter reads (layers 19, 23, 27, 31, 35, the attention input after the
   hyper-connection mix — the same point SGLang's Qwen4 support taps). Stock vLLM allows only MTP and n-gram drafting for Qwen4.
2. **NVFP4 KV cache on GB10**: FlashInfer's NVFP4 attention kernel built for SM121 (upstream ships it for SM120 only).
3. **Draft depth per request**: each request starts at 7 draft tokens and moves between 2 and 7 by its recent acceptance —
   code stays at 7, free prose settles near 3. Faster than a fixed 7 on code and prose, equal on mixed text and JSON.
4. **The drafter scores its candidates with an NVFP4 copy of the output head**, made at load (0.27 GB instead of 1 GB read per
   step). The model verifies every draft with the shipped bf16 head, so the text is the model's own.
5. **GEMM plans tuned on GB10** for Qwen4's bf16 layers (vLLM ships plans for other shapes).

## Measured

One DGX Spark, image v1, the shipped `recipe.yaml`.

| | v1 |
|---|---|
| thinking-on request (pasture + fish), c=1: thinking / code / peak | 70 / 94 / 149 tok/s |
| gauntlet pages (6 pastures + 6 fish) | 9.5 / 12 |
| max context per request | 300,000 tokens (model: 1,048,576) |
| KV pool | 5,589,473 tokens (NVFP4) |
| prefill, 128k-token prompt | 5,849 tok/s |
| first token, 1k prompt | 0.30 s |
| same long prompt again (prefix cache) | 0.29 s first token at 128k |

**Throughput** (tok/s; thinking off, every stream kept busy, 300-s windows, 3 runs each)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 135 | 207 | 312 | 388 | 440 | 562 | 662 |
| mixed | 107 | 177 | 270 | 337 | 400 | 509 | 600 |
| structured (JSON) | 98 | 154 | 246 | 313 | 370 | 479 | 562 |
| prose | 56 | 95 | 157 | 204 | 249 | 313 | 375 |

Prose is the slowest: no drafter predicts free storytelling well at the model's default temperature (about 1.9 tokens per
step, against 5.6 on code).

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
