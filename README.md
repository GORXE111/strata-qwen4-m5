<div align="center">

# strata-qwen4-m5

**Run the full Qwen4-35B-A3B — all 22.6 GB of experts — on a 16 GB MacBook Air.**
192K context · image input · lossless speculative decoding · one command to start

[![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen4--35B--A3B--Strata--M5--16GB-yellow)](https://huggingface.co/Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Weights: Apache-2.0](https://img.shields.io/badge/weights-Apache--2.0-green)](NOTICE)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-16%20GB-black?logo=apple)

English · [简体中文](README.zh-CN.md)

![Qwen4-35B-A3B on a 16 GB MacBook Air](assets/hero.png)

</div>

## Why this exists

Qwen4-35B-A3B is a mixture-of-experts model: only ~3B parameters are active per token, but the expert weights alone are 22.6 GB — more than a 16 GB Mac can hold. The usual answer is a smaller, more aggressively compressed variant, which costs quality.

This project keeps the **complete Balanced expert set** and streams it: the hottest experts live in an 8 GB GPU arena, the rest are read from the internal SSD the moment the router asks for them. A tuned fork of the [Strata](https://github.com/Niko1221/Strata) Metal engine makes that fast enough for daily use — and every speed-up is **lossless**: outputs are bit-identical to the reference build.

## Results

Measured on a MacBook Air M5 (16 GB unified memory, 10-core GPU, fanless), zero sudo.

| | |
|---|---|
| **Context** | 196,608 tokens (192K) + image input |
| **Benchmarks** | 6-axis average **90.4%** — within one question of the BF16 model card on GPQA and AIME, above it on LiveCodeBench |
| **Lossless** | 697-token held-out set vs the reference build: **KL = 0.00000000**, Top-1 = Top-5 = 100% |
| **Decode** (default) | math ≈ 27 tok/s · code edit ≈ 26 · new code ≈ 18 · prose ≈ 19 |
| **Prefill** | ≈ 250–270 tok/s from 4K to 64K prompts |
| **Memory headroom** | 531 MiB of GPU memory still free after loading |

![Benchmarks](assets/benchmarks.png)

| Benchmark | Score | BF16 model card |
|---|---:|---:|
| GPQA Diamond | 86.7% (26/30) | 86.9% |
| AIME 2025-I (`effort=high`) | 86.7% (13/15) | 93.3% |
| LiveCodeBench | 80.0% (12/15) | 76.3% |
| LiveBench reasoning + language | 100% (16/16) | — |
| Agent / engineering tasks | 88.9% (8/9) | — |
| 192K needle + chart QA | 100% (9/9) | — |

![Speed](assets/speed.png)

The default mode uses **DFlash2 speculative decoding**: a small drafter proposes several tokens and the full model verifies them in one pass, so the output never changes. It pays off when drafts are usually right (math, code edits: 89–92% accepted). For free-form writing, the plain mode (`--192k`) is just as fast.

## Quick start

**Requirements**

- Apple Silicon Mac with **16 GB** or more unified memory
- About **55 GB free on the internal SSD** — experts are streamed from disk, so an external drive will be slower
- The upstream [Strata](https://github.com/Niko1221/Strata) runtime, installed once (it provides the serve front-end and the vision component)
- The Hugging Face CLI: `brew install huggingface-cli`

**Install and run**

```bash
git clone https://github.com/GORXE111/strata-qwen4-m5.git
cd strata-qwen4-m5
./scripts/install.sh              # downloads ~50 GB of weights, installs the engine to ~/strata-qwen4-m5
~/strata-qwen4-m5/run-qwen4.sh    # starts the server (about 20 s, then a 15 s background warm-up)
```

**Use it**

Any OpenAI-compatible client works:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-balanced",
  "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++20."}]
}'
```

An Anthropic-compatible API and a web UI are served at `http://127.0.0.1:8080`.

**Modes**

| Command | Mode | Best for |
|---|---|---|
| `run-qwen4.sh` | DFlash2 speculative decoding (default) | math, code edits, agents |
| `run-qwen4.sh --192k` | plain decoding | free-form writing, long prefill |
| `run-qwen4.sh --192k-high` | plain, `reasoning_effort=high` by default | competition math |
| `run-qwen4.sh --stop` / `--status` | stop the server / health check | |

## How it works

![How 22.6 GB of experts fit in 16 GB](assets/memory.png)

- **Expert streaming.** 4,471 of the 10,240 experts stay resident on the GPU, chosen by a usage profile and then managed by LRU. A miss costs about 0.6 ms per 2 MB expert from the SSD; in steady decoding 93–97% of expert reads hit memory.
- **Prefetch.** While layer *l* computes, the router of layer *l + 1* is applied to the same hidden state, and the experts it predicts are fetched in the background.
- **Lossless speed-ups.** Every kernel change is checked bit for bit: same accumulation order, same results. Every release must pass a held-out KL gate (KL = 0) and byte-identical greedy outputs on code, edit, prose and math prompts.

### What changed vs upstream Strata

| Version | Change | Effect |
|---|---|---|
| v12 | MoE kernels with no threadgroup memory, MRU expert recycling during prefill, 512-row prompt chunks | 4K prefill 93 → 250 tok/s |
| v12.1 | Q5_0 dense weights + Q6_K LM head, `raw_opt` fix | dense-weight error halved at the same speed |
| v14 | DFlash2 drafter (Q4_0 40K-token head, FP16 KV), per-token expert prefetch | math decode ≈ 17 → 25 tok/s |
| v15 | compact-register Q6_K / Q5_0 GEMV, GPU-first prefetch, smaller drafter (273 MiB) | code edit +23% |
| v16 | row-grouped `gr_down`, fused router GEMV, prompt-kernel warm-up | first long prompt 16 s → 3 s |

The full engineering log, including every experiment that was rejected and why, is in [docs/PLAN-balanced192k-turbo.md](docs/PLAN-balanced192k-turbo.md). [docs/REVIEW-v16-headroom.md](docs/REVIEW-v16-headroom.md) analyses where the remaining time goes and what is left to gain.

## Limitations

- Tested on one machine: MacBook Air M5, 16 GB. Other Apple Silicon Macs should work but have not been measured.
- The Air has no fan: after an hour or more of continuous load it throttles (decode up to ~7% slower, long prefill more).
- Weights must be on the internal SSD; expert streaming is bandwidth-bound.
- The dense weights are Q5_0 (Q6_K LM head) and the experts use Strata's Balanced mixed-precision format. "Lossless" refers to the engine optimizations, not to the quantization itself.

## Repository layout

| Path | Content |
|---|---|
| `engine/` | Strata source tree with the v16 changes (MIT, © Niko1221 and the Strata contributors) |
| `bin/strata` | prebuilt arm64 engine |
| `runtime/metal/` | Metal kernel sources compiled at start; must sit beside the binary |
| `configs/` | server configs (templates filled in by `install.sh`) |
| `scripts/` | `install.sh`, `run-qwen4.sh` |
| `bench/` | KL held-out gate and reference, 6-axis benchmark suite |
| `docs/` | engineering log, headroom review, raw results, figure script |
| `assets/` | figures used here and on Hugging Face |
| `patches/` | the engine diff against upstream Strata |

## Credits and license

- **Code** in this repository: MIT ([LICENSE](LICENSE)). `engine/` keeps its upstream MIT license.
- **Weights** ([Hugging Face](https://huggingface.co/Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB)): Apache-2.0, derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) and [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Details in [NOTICE](NOTICE).
- Built on the [Strata](https://github.com/Niko1221/Strata) engine by Niko1221 and contributors.
