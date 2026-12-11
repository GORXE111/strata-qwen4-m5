<div align="center">

# strata-qwen4-m5

**在 16GB MacBook Air 上运行完整的 Qwen4-35B-A3B（22.6 GB 专家全部保留）**
192K 上下文 · 支持看图 · 投机解码零损失 · 一条命令启动

[![Hugging Face 权重](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen4--35B--A3B--Strata--M5--16GB-yellow)](https://huggingface.co/Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB)
[![代码 MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![权重 Apache-2.0](https://img.shields.io/badge/weights-Apache--2.0-green)](NOTICE)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-16%20GB-black?logo=apple)

[English](README.md) · 简体中文

![Qwen4-35B-A3B on a 16 GB MacBook Air](assets/hero.png)

</div>

## 为什么做这个

Qwen4-35B-A3B 是混合专家（MoE）模型：每个 token 只激活约 3B 参数，但光专家权重就有 22.6 GB，16GB 的 Mac 装不下。常见做法是换一个压得更狠的小版本，代价是智力下降。

这个项目保留**完整的 Balanced 专家集**，改成流式读取：最常用的专家常驻 8 GB 的 GPU 专家池，其余的在路由需要时立刻从内置 SSD 读入。我们基于 [Strata](https://github.com/Niko1221/Strata) Metal 引擎做了一系列优化，让速度足够日常使用；而且**每一项提速都是零损失的**，输出与基准版本逐位一致。

## 实测结果

测试机：MacBook Air M5（16GB 统一内存，10 核 GPU，无风扇），全程不需要 sudo。

| | |
|---|---|
| **上下文** | 196,608 token（192K），支持图片输入 |
| **智力** | 六维均分 **90.4%**：GPQA、AIME 与官方 BF16 原版只差一题以内，LiveCodeBench 还高于原版 |
| **零损失** | 697-token 留出集对比基准版本：**KL = 0.00000000**，Top-1 / Top-5 均为 100% |
| **解码**（默认档） | 数学约 27 tok/s · 代码编辑约 26 · 写新代码约 18 · 中文长文约 19 |
| **预填充** | 4K 到 64K 提示词约 250–270 tok/s |
| **显存余量** | 加载完成后仍有 531 MiB 空闲 |

![评测结果](assets/benchmarks.png)

| 评测 | 本项目 | 官方 BF16 |
|---|---:|---:|
| GPQA Diamond | 86.7%（26/30） | 86.9% |
| AIME 2025-I（`effort=high`） | 86.7%（13/15） | 93.3% |
| LiveCodeBench | 80.0%（12/15） | 76.3% |
| LiveBench 推理 + 语言 | 100%（16/16） | — |
| 工程与工具代理 | 88.9%（8/9） | — |
| 192K 大海捞针 + 图表问答 | 100%（9/9） | — |

![速度](assets/speed.png)

默认档使用 **DFlash2 投机解码**：小模型先猜几个 token，完整模型一次性校验，所以输出永远不变。草稿命中率高的任务提速最明显（数学、代码编辑的接受率 89–92%）；写新代码、长文这类任务，纯解码档（`--192k`）一样快。

## 快速开始

**需要准备**

- Apple Silicon Mac，统一内存 **16GB** 或以上
- **内置 SSD** 约 55 GB 空闲空间：专家要从磁盘流式读取，放外置盘会变慢
- 上游 [Strata](https://github.com/Niko1221/Strata) 运行时，安装一次即可，它提供服务前端和看图组件
- Hugging Face 命令行工具：`brew install huggingface-cli`

**安装并启动**

```bash
git clone https://github.com/GORXE111/strata-qwen4-m5.git
cd strata-qwen4-m5
./scripts/install.sh              # 下载约 50 GB 权重，引擎安装到 ~/strata-qwen4-m5
~/strata-qwen4-m5/run-qwen4.sh    # 启动服务（约 20 秒，之后后台预热约 15 秒）
```

**调用**

任何 OpenAI 兼容的客户端都可以直接用：

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-balanced",
  "messages": [{"role": "user", "content": "用 C++20 写一个无锁 SPSC 环形队列"}]
}'
```

`http://127.0.0.1:8080` 上同时提供 Anthropic 兼容接口和网页界面。

**档位**

| 命令 | 档位 | 适合 |
|---|---|---|
| `run-qwen4.sh` | DFlash2 投机解码（默认） | 数学、代码编辑、Agent |
| `run-qwen4.sh --192k` | 纯解码 | 自由写作、长提示词预填充 |
| `run-qwen4.sh --192k-high` | 纯解码，默认 `reasoning_effort=high` | 竞赛数学 |
| `run-qwen4.sh --stop` / `--status` | 停止服务 / 健康检查 | |

## 工作原理

![22.6 GB 专家如何放进 16GB](assets/memory.png)

- **专家流式读取**：10,240 个专家里有 4,471 个常驻 GPU，先按使用画像预装，之后用 LRU 管理。没命中时从 SSD 读一个 2 MB 专家约 0.6 ms；稳定解码时 93–97% 的专家读取命中内存。
- **预取**：第 *l* 层计算的同时，用第 *l + 1* 层的路由器预测下一层要用的专家，后台提前读入。
- **零损失提速**：每个内核改动都逐位核对，累加顺序和结果完全相同。每次发版都必须通过留出集 KL 门禁（KL = 0），并且代码、编辑、中文、数学四类贪心输出逐字一致。

### 相对上游 Strata 的改进

| 版本 | 改动 | 效果 |
|---|---|---|
| v12 | 不用线程组内存的 MoE 内核、预填充时 MRU 回收专家、512 行提示词分块 | 4K 预填充 93 → 250 tok/s |
| v12.1 | 稠密层 Q5_0 + 输出层 Q6_K，修复 `raw_opt` | 同速度下稠密层误差减半 |
| v14 | DFlash2 草稿器（Q4_0 4 万词表头、FP16 KV），逐 token 专家预取 | 数学解码约 17 → 25 tok/s |
| v15 | 低寄存器 Q6_K / Q5_0 矩阵向量内核、GPU 先行预取、草稿器瘦身到 273 MiB | 代码编辑 +23% |
| v16 | 行分组 `gr_down`、路由计算合并、启动预热预填充内核 | 首个长请求 16 秒 → 3 秒 |

完整研发记录（包括每个被否决的实验和原因）见 [docs/PLAN-balanced192k-turbo.md](docs/PLAN-balanced192k-turbo.md)；剩余耗时分布和还能提升多少，见 [docs/REVIEW-v16-headroom.md](docs/REVIEW-v16-headroom.md)。

## 局限

- 只在一台机器上测过：MacBook Air M5 16GB。其他 Apple Silicon Mac 理论上可用，但没有实测。
- Air 没有风扇，连续高负载一小时以上会降频：解码最多慢约 7%，长提示词预填充降得更多。
- 权重必须放在内置 SSD 上，专家流式读取受磁盘带宽限制。
- 稠密层是 Q5_0（输出层 Q6_K），专家用的是 Strata 的 Balanced 混合精度格式。「零损失」指的是引擎优化不改变输出，不是指量化本身没有误差。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `engine/` | 包含 v16 改动的 Strata 源码（MIT，© Niko1221 及 Strata 贡献者） |
| `bin/strata` | 预编译的 arm64 引擎 |
| `runtime/metal/` | 启动时编译的 Metal 内核源码，必须和二进制放在一起 |
| `configs/` | 服务配置模板，由 `install.sh` 填入路径 |
| `scripts/` | `install.sh`、`run-qwen4.sh` |
| `bench/` | KL 留出集门禁和参考数据、六维评测脚本 |
| `docs/` | 研发记录、复盘报告、原始结果、出图脚本 |
| `assets/` | 本页和 Hugging Face 使用的图片 |
| `patches/` | 相对上游 Strata 的引擎改动 |

## 致谢与许可

- 本仓库**代码**：MIT（[LICENSE](LICENSE)）；`engine/` 保留上游的 MIT 许可。
- **权重**（[Hugging Face](https://huggingface.co/Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB)）：Apache-2.0，来源于 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) 和 [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)，详见 [NOTICE](NOTICE)。
- 基于 Niko1221 及贡献者的 [Strata](https://github.com/Niko1221/Strata) 引擎。
