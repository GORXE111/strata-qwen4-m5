# strata-qwen4-m5

![Qwen4-35B-A3B on a 16 GB MacBook Air](assets/hero.png)

**Full-precision-equivalent Qwen4-35B-A3B on a 16 GB fanless MacBook Air (M5): 192K context + vision, zero-loss speculative decoding.**

[中文说明见下方](#中文说明)

This repo is a tuned fork of the [Strata](https://github.com/Niko1221/Strata) Metal engine (MIT) plus the configs, launcher, benchmarks and reports for running the **complete 22.6 GB Balanced expert set** of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a 16 GB machine by streaming experts from the internal SSD.

Weights (≈50 GB, ready to run): **[huggingface.co/Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB](https://huggingface.co/Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB)**

## Results (MacBook Air M5, 16 GB, 10-core GPU, zero sudo)

| | Value |
|---|---|
| Context / modalities | 196,608 tokens (192K) + image input |
| Quality vs the v12.1 reference build | 697-token held-out set: **KL = 0.00000000, Top-1 = 100%, Top-5 = 100%** |
| 6-axis benchmark average | **90.4%** — GPQA Diamond 86.7% (BF16 card: 86.9%), AIME 2025-I 86.7% (13/15), LiveCodeBench 80.0% (BF16: 76.3%), LiveBench reasoning+language 100%, agent/engineering 88.9%, 192K needle + chart QA 100% |
| Decode, DFlash2 mode (default) | AIME math ≈ 27 tok/s · code edit ≈ 26–28 · new code ≈ 18–19 · Chinese prose ≈ 18–19 |
| Decode, plain mode (`--192k`) | new code ≈ 19–20 tok/s |
| Prefill | 4K ≈ 260–270 tok/s, 64K ≈ 265 tok/s |
| Free GPU memory after load | 531 MiB (DFlash2) / 578 MiB (plain) |

Speculative decoding (DFlash2, 40K-token Q4_0 draft head) is exact: every token is verified by the full model, and greedy outputs are byte-identical to plain decoding.

![Benchmarks](assets/benchmarks.png)

![Speed](assets/speed.png)

## How 22.6 GB of experts fit in 16 GB

The hottest experts are kept in an 8 GB GPU arena (4,471 of 10,240); the rest are read from the internal SSD when the router asks for them, about 0.6 ms per 2 MB expert. In steady decoding 93–97% of expert reads hit memory, and the next layer's predicted experts are prefetched while the current layer computes.

![Memory layout](assets/memory.png)

## What changed vs upstream Strata (v12 → v16)

- `bal5` MoE kernels with zero threadgroup memory; MRU expert recycling during prefill; 512-row prompt chunks (4K prefill 92.6 → 250 tok/s).
- Q5_0 dense weights + Q6_K LM head with a `raw_opt` fix (KL vs lossless Q8 halved, no speed cost).
- DFlash2 drafter with a Q4_0 40K head, FP16 KV, no lineage log (273 MiB), per-token top-k expert prefetch.
- Compact-register Q6_K / Q5_0 multi-token GEMV (−21% / −14%), GPU-first post-signal prefetch, O(1) slot reuse.
- v16: row-grouped compact `gr_down` (−20%), fused current/next-layer router GEMV, prompt-kernel warm-up at start.

Full engineering log with every accepted and rejected experiment: [docs/PLAN-balanced192k-turbo.md](docs/PLAN-balanced192k-turbo.md). Headroom analysis: [docs/REVIEW-v16-headroom.md](docs/REVIEW-v16-headroom.md). The engine diff against upstream: [patches/m5-16gb-v16.patch](patches/m5-16gb-v16.patch).

## Install

Requirements: Apple Silicon Mac with 16 GB+ unified memory, ~55 GB free on the **internal** SSD (experts are streamed from disk), macOS with Metal, and the upstream [Strata](https://github.com/Niko1221/Strata) runtime installed once (it provides the serve front-end and the vision component).

```bash
git clone https://github.com/GORXE111/strata-qwen4-m5.git && cd strata-qwen4-m5
./scripts/install.sh                 # downloads ~50 GB from Hugging Face, installs the engine to ~/strata-qwen4-m5
~/strata-qwen4-m5/run-qwen4.sh       # default: DFlash2 mode;  --192k plain;  --192k-high effort=high;  --stop;  --status
```

OpenAI-compatible API: `http://127.0.0.1:8080/v1`, model `qwen4-35b-a3b-balanced` (Anthropic-compatible API and web UI on `http://127.0.0.1:8080`).

Building the engine from source instead of using `bin/strata`: see `engine/` (CMake, the Metal backend under `engine/metal`).

## Repository layout

| Path | Content |
|---|---|
| `engine/` | Strata source tree with the v16 changes (MIT, © Niko1221 and the Strata contributors) |
| `bin/strata` | prebuilt arm64 engine (v16) |
| `runtime/metal/` | Metal kernel sources the engine compiles at start (must sit beside the binary) |
| `configs/` | serve configs (templates filled by `install.sh`) |
| `scripts/` | `install.sh`, `run-qwen4.sh` |
| `bench/` | KL held-out gate tool and reference, 6-axis benchmark suite scripts |
| `docs/` | engineering log, headroom review, radar report, raw results; `docs/figures/make_figures.py` regenerates `assets/` |
| `assets/` | the figures used in this README and on Hugging Face |

## Licenses

- Code in this repo: MIT (see `LICENSE`); `engine/` keeps its upstream MIT license.
- Model weights (Hugging Face repo): Apache-2.0, derived from Qwen/Qwen4-35B-A3B, strata-engine/Qwen4-35B-A3B-Strata and RadixArk/Qwen4-35B-A3B-Dflash2 (all Apache-2.0). See `NOTICE`.

---

## 中文说明

在 **16GB 无风扇 MacBook Air（M5）** 上运行**完整 22.6 GB 专家**的 Qwen4-35B-A3B：192K 上下文 + 看图，投机解码零智商损失。图表与上方英文部分共用（`assets/`）。

- **原理**：最热的 4,471 个专家常驻 8 GB GPU 专家池，其余按需从内置 SSD 读取（每个 2 MB 专家约 0.6 ms），稳态 93–97% 的专家读取命中内存。

- **智力**：六维均分 **90.4%**（GPQA 86.7%、AIME 2025-I 13/15、LiveCodeBench 80.0%、LiveBench 100%、工程代理 88.9%、192K 长文 + 看图 100%）。697-token 留出集对比基准 **KL = 0.00000000**。
- **速度**：默认 DFlash2 档，数学约 27、代码编辑约 26–28、写新代码约 18–19 tok/s；4K 预填充约 260–270 tok/s；加载后空闲显存 531 MiB。
- **安装**：先装一次上游 [Strata](https://github.com/Niko1221/Strata) 运行时，然后执行 `./scripts/install.sh`（会从 Hugging Face 下载约 50 GB 权重），再运行 `~/strata-qwen4-m5/run-qwen4.sh`。
- **接口**：OpenAI 兼容 `http://127.0.0.1:8080/v1`，模型名 `qwen4-35b-a3b-balanced`。
- 完整研发记录（每个采纳和否决的实验）见 [docs/PLAN-balanced192k-turbo.md](docs/PLAN-balanced192k-turbo.md)，剩余空间评估见 [docs/REVIEW-v16-headroom.md](docs/REVIEW-v16-headroom.md)。
