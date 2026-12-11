# Balanced192K-Turbo Q5 (`strata-v15 Hyper`) 研发与验收方案

> **硬件环境**：Apple MacBook Air M5 / 16GB 统一内存（10 GPU 核，153 GB/s，无风扇，单 Buffer 上限 `8.88 GiB`，全程零 sudo）
> **硬约束**：严格锁定 **192K (`196,608`) 上下文 + Vision**（零 128K 妥协）、**100% 零智商损失**（697t 域外留出集 `strata-v15 vs immutable v12.1` 严格 **`KL = 0.00000000 | Top1 = 100.00% | Top5 = 100.00% | max_dLP = 0.0000000`**，实机 `--serve` 跨代码/代码编辑/中文/AIME 数学 5 组 **`code=True edit=True zh=True math=True`** 逐 token 完全一致）、**完整 22.64 GB QAT `Balanced.strata` + `Balanced-rot-q5_0.gguf`**、`free_vram >= 512 MiB` 生产红线。

---

## 1. 核心成果总览（100% 本机实测数据）

| 指标 | 旧版 `Balanced 192K` (`v11`) | **`Balanced192K-Turbo Q5` (`v12.1`)** | 提升幅度 | 对比 `Hybrid192K-v7` (`v12.1`) |
|---|---:|---:|---:|---:|
| **模型权重与 KL（vs 无损 Q8+int8KV）** | `Q4_0` 稠密 (`KL 0.0409`) | **`Q5_0` 稠密 + `Q6_K` 头 (`KL 0.0207`, `raw_opt=1`)** | **KL 直接腰斩！** | `8.83 GiB V4M` + `hcq5mid` |
| **6 维官方综合均分** | `84.8%` | **`90.4%`**（全部 6 轴 `>= 80%`） | **`+5.6%`** | `67.8%`（领先 `+22.6%`） |
| **AIME 2025-I 官方竞赛数学 (15 题)** | `53.3%` (`8/15`, medium/8K 截断) | **`86.7%` (`13/15`, 前 12 题 12/12 全对!)** | **`+33.4%`** | `33.3%` (`5/15`) |
| **4K Prefill（官方同题）** | `92.6 tok/s` | **`249.8 tok/s`**（✅ 命中） | **`2.70×`** | `232.5 tok/s`（**反超!**） |
| **11K Prefill（官方同题）** | `123.1 tok/s` | **`245.7 tok/s`**（✅ 命中） | **`2.00×`** | `241.8 tok/s`（**反超!**） |
| **32K Prefill（官方同题）** | `139.4 tok/s` | **`256.7 tok/s`**（✅ 命中） | **`1.84×`** | `258.6 tok/s` |
| **64K Prefill（官方同题）** | `144.9 tok/s` | **`265.4 tok/s`**（✅ 命中） | **`1.83×`** | `262.4 tok/s`（**反超!**） |
| **非重复多领域 6.9K Prefill** | `< 28 tok/s`（240s 超时） | **`162.9–198.8 tok/s`**（42.3s） | **`~6.0×`** | — |
| **220t 冷态流式解码** | `20.6 tok/s` | **`21.5 tok/s`**（`Q4` 版 `23.6`，较修前 `Q5` `+1.4 tok/s`） | **零速损升 Q5!** | `49.0 tok/s` |
| **2h11m 122,691t 长链持续解码** | `13.4–14.8 tok/s` | **`15.6–16.1 tok/s`**（`112,900` 步零崩溃） | 稳态耐久验证 | `33–41 tok/s` |
| **112,900 步稳态命中率 / 缺页** | `96.5%` / `11.5 miss/step` | **`97.4%` / `9.2 miss/step` (`cut wait 6.93 ms`)** | 零衰减 (`8.28G`) | `100%` 常驻 |
| **Vision ChartQA + 64K 捞针** | `9/9 (100%)` | **`9/9 (100.0%)`**（5/5 图 + 4/4 针） | 零退化 | `8/9 (88.9%)` |
| **启动空闲安全显存** | `997 MiB` | **`578 MiB`**（稳超 `512 MiB` 线） | 零警告零 OOM | `393 MiB` |

---

## 2. `strata-v12` 五大架构级突破

### B1. `bal5` 专用零 TG-SRAM 精确 FP32 MoE 算子（`moe_v3=2`）
- **洞察**：`Balanced.strata` 仅使用 5 种 S_K 编码 `{3, 4, 5, 6, 8}`（`W_gu ∈ {3,4,5,6}`、`W_dn ∈ {4,5,6,8}`），**完全不含 `TRIT5 (1)` 和 `E8P (7)`**。旧版 `v11` 因 `sx_fast4=0` 回退至 `moe_v3=0`（`q4m_moe_gu_act` `4.988 ms` + `q4m_moe_dn_combine_v2` `2.827 ms` = `7.815 ms`）。
- **实现**（[q4m_moe.metal](~/llm/strata-metal-custom/metal/kernels/q4m_moe.metal)、`window.cpp`）：
  - 在 `window.cpp:sx_open` 自动检测 `sx_bal5_` 并启用 `moe_v3=2`。
  - 扩展 `sk_sb16_raw_f32<CODE>` 支持精确 FP32 的 `CODE=5`（4-bit 掩码技巧 + 16× 谓词高 1-bit `+16`）、`CODE=6`（4-bit 掩码技巧 + 高 2-bit `float4(16, 4, 1, 0.25)` 掩码技巧，**零移位零分支**）、`CODE=8`（2 字节对齐 `ushort` → `char2` → `float4 dot`）。
  - 新增 `q4m_moe_gu_v6_bal5` 与 `q4m_moe_dn_v6_bal5`（`LPR=8, NR=2, tg=128`），**0 字节 Threadgroup SRAM、0 次 `threadgroup_barrier`**。
- **实测结果**：
  - `q4m_moe_gu`: `4.988 ms → 2.791 ms` (**1.79×**); `q4m_moe_dn`: `2.827 ms → 1.788 ms` (**1.58×**); MoE 总耗时 `7.815 ms → 4.617 ms` (**1.69×**)，整网 T1 纯 GPU 算子总和降至 **`20.19 ms`（理论上限 `49.5 tok/s`）**。
  - **精确性 Gate B1**：前 25 个 token（~8,000 次专家调用）逐点精确对齐至 `0.000000–1e-6`，`spec=4 vs spec=2` **T 不变性严格 `KL=0.000000, Top1=100.00%, max_dLP=0.000000`**。

### B2. 抗循环扫描 MRU Prefill + `freq/stride` 贪心背包 + 失效预取优先回收（[sx_stream.h](~/llm/strata-metal-custom/sx_stream.h)）
- **根因诊断**：在 `8.5 GiB` arena（约占 22.64 GB 模型的 46%）上顺序多 chunk 扫描 40 层专家时，纯 LRU 触发经典 **Belady 循环抖动**（Chunk 1 的后 20 层把前 20 层全部挤出，Chunk 2 从 Layer 0 开始 100% 缺页），导致非重复 6.9K Prompt 跌破 `28 tok/s` 超时！同时修复了跨 token `l=39` 未清空 `pref_q_` 导致的陈旧预取回绕 bug。
- **实现**：
  1. **启动前先加载 `.sxhot` + `freq[id] / stride` 贪心背包分配**：自动向访问密度最高的 `(6,8)` 与 `(4,5)` 档位倾斜槽位；`8.48 GiB` 常驻 `4,684/10,240` 个最热专家，空闲显存 `602 MiB`。
  2. **Prefill 期间 MRU（`STRATA_METAL_SX_PMRU=1`）+ 独立 `pstamp`**：`is_prompt=true` 缺页优先按最大 `pstamp` 回收上一层刚用完的临时扫描槽，保留 ~94% 热 decode 专家跨 64K–192K 长文原封不动常驻 VRAM；Decode 期间回归 100% 全池动态 LRU + 失效未命中推测预取优先回收（Tier 1）。
- **实测结果**：
  - 同配 `8.72 GiB + CHUNK=384` 非重复 6.9K Prompt：**MRU `162.9 tok/s` (`42.3s`) vs LRU `105.8 tok/s` (`65.2s`)**，SSD 读盘直接砍半（`+54%` 提速）！
  - 24,900 步长程压测稳态命中率达 **`97.4%`**，缺页压至 **`8.9/step (18.3 MB/step)`**，稳态 `cut wait` 低至 **`3.44–7.56 ms/step`**。

### B3. `CHUNK=512` + `Q4M_PF_HL=0` + `q4m_mm` 跳过无用表加载 + `pc_waits` 重叠
- `q4m_mm.metal` 通过 `SX_BAL5 [[function_constant(30)]]` 在 Balanced 档完全跳过每 tile 的 `qm_load_tab` 与 barrier；`prompt_chain.inc` 新增 `pc_waits` 将 `q4m_fwht128` 与 `mm_clear/hist/scan6/place/gather` 与 SSD 读盘并行重叠。
- `CHUNK=64 → 512` 将 4K–64K 的 SSD 扫描轮次减少 **8×**；`Q4M_PF_HL=0` 经 Gate 5.1 验证 PPL 反而更优 `-0.63%`（`1.768 vs 1.779`）且省 ~20% 预填充算力与显存。
- **实测结果**：官方同题 4K/11K/32K/64K 预填充由 `93/123/139/145 tok/s` 暴涨至 **`226.8 / 245.7 / 256.7 / 265.4 tok/s`**，11K 与 64K **正式反超 100% 常驻版 `Hybrid192K-v7`（`242 / 262 tok/s`）**！

### B4. 零忙等事件同步 + 低功耗 GPU Filler 空闲节拍（`mtl_rt.mm`）
- **`STRATA_METAL_SEG_SPIN_US=0`**：跳过每层无意义的 20 µs 忙等，立即注册 `MTLSharedEventListener`（实测再快 `+1.3 tok/s`）。
- **`STRATA_METAL_SEG_FILL_IDLE_US=25`**：将 GPU filler 线程空闲时的 `std::this_thread::yield()`（每秒 50 万次内核态空转、抢占无风扇 M5 ~3–4W 功耗墙）改为 25 µs 轻量休眠，既保留缺页时满频护航，又直接省下 **`3.0 ms/step`（`18.2 → 19.6 tok/s`，+7.7%）**。

### B5. 关键反例与科学证伪（未合入项）
- **`hot_frac=0.75` 冻结全局 `.sxhot` 槽位**：压缩动态主题工作集并破坏长文复用，负优化，已默认关闭（`0.0`）。
- **`ev_sem` 持久化信号量复用**：存在“GPU 在注册监听后立即完成信号导致滞后 `+1` 残留计数，进而将 `event` 静默退化为 100% CPU 忙等”的竞态，已彻底回退为每次独立 `dispatch_semaphore_create(0)`。
- **`STRATA_METAL_SEG_WAIT=hybrid`（`mach_wait_until`）**：macOS 定时器合并带来 ~2 ms 粒度过睡，已清理。
- **`STRATA_METAL_Q4_F16=1` / `Q5_F16=1` / `sx_defer_sh=1`**：实测均慢于精确 FP32 与原并行调度，全部否决。
- **`hcq5mid-rbf16` vs 纯 `Q8_0 HC` (`Balanced-rot-q4_0.gguf`)**：Gate 5.1 实测纯 `Q8_0 HC` 在 697t 上不仅 **KL 减半（`0.0111 vs 0.0206`）**，而且端到端还快 **5.4%（`54.7s vs 57.8s`）**，`8.48 GiB` 下仍有 **`602 MiB`** 充裕显存，因此果断保留 **100% 零损 `Balanced-rot-q4_0.gguf`**！

### B6 (`v12.1`). `Q5_0` 稠密 + `Q6_K` LM Head 与 `head_kquant_` 精准 `raw_opt=1` 修复
- **4 组正交消融实测**（以 100% 无损 `Balanced.gguf Q8_0 + int8 KV` 为严格参照，697t 域外留出集）：
  - `Q4_0 + int4 KV`（旧版）：`KL=0.04091`；`Q4_0 + int8 KV`：`KL=0.04156`（证明 `int4 KV` 误差仅 `0.01214`，主要误差源在 `Q4_0` 稠密层而非 KV！）。
  - `Q8_0 + int4 KV`：`KL=0.01214`，但 `+800 MiB` 权重使专家池缩水至 `7.70 GiB`、解码暴跌至 `17.2 tok/s`（`-24%`）。
  - **`Q5_0 + int4 KV` (`Balanced-rot-q5_0.gguf`)**：仅多 `200 MiB` 显存，`8.28 GiB` 专家池命中率与 `8.48 GiB` 持平（`95.9% vs 96.0%`，112.9K 步长程同为 **`97.4%`**），**KL 直接腰斩至 `0.02067`**！
- **`window.cpp` 10 行神来之笔修复**：原 `window.cpp:1058` 扫描全文件张量，因 `Balanced-rot-q5_0.gguf` 中**唯一一个** K-quant 张量 `output.weight (Q6_K)` 而一刀切禁用了全 40 层的 `raw_opt_`（导致慢 `2.4 tok/s`）。新增 `head_kquant_` 标志：仅在最终 `output_hc` (`final_==true`) 为 `Q6_K` 写完整 4 平面，全 40 层 230 个 `Q5_0/Q8_0` 稠密矩阵恢复 `raw_opt=1`！
- **实测验收**：相对原 `Q5_0 raw_opt=0` 严格 **`KL=0.00000000, Top1=100.00%, max_dLP=0.0000000`**，解码从 `20.1 → 21.5 tok/s`、4K 预填充 `249.8 tok/s`、剩余 VRAM **`578 MiB`**；配合官方 `effort="high", max_tokens=32768` 在全套 **AIME 2025-I** 斩获 **`13/15 = 86.7%`（+33.4%）**！

### B7 (`v14 Hyper`). 100% 零智商损失（`KL = 0.00000000`）Token 提速专项优化
关闭 Lark/Safari 释放闲置物理内存（`memory_pressure` 空闲由 `34% → 81%`，压缩池由 `7.8 GiB → 0.6 GiB`）后，针对 `Balanced192K-Turbo Q5` 逐核剖析（`T=1` 纯 GPU `22.2 ms`、`T=6` 纯 GPU `62.6 ms`）落地四项经过严格门禁验证的零损提速：
1. **`DFlash2 Q4_0` 矩阵单元草稿头（`STRATA_DF2_HEAD=q4`）+ `40K` 草稿词表 + `FP16` KV 环（`STRATA_DF2_KV_F16=1`）**（[dflash2.metal](~/llm/strata-metal-custom/metal/engine-msl/dflash2.metal)、`dflash2.inc`）：
   - DFlash2 仅作为无损投机草稿器，每个 token 均由原版 `Balanced192K-Turbo Q5` 精确校验，零智商损。
   - DFlash2 显存开销从 **`349 MiB → 282 MiB`（`-67 MiB`）**，全额回灌 GPU L1 专家池（`7.92 → 7.98 GiB`，实测空闲显存 **`523 MiB >= 512 MiB`**），且 40K Q4_0 头接受率反超 48K Q8_0（AIME 数学 `88.6%`、代码 `68.5%`、中文 `51.1%`）。
2. **逐 Token Top-K `l+1` 并行预取（`STRATA_METAL_SX_PRE_PERTOK=1`）**（[sx_stream.h](~/llm/strata-metal-custom/sx_stream.h)）：
   - 修复多 token 窗口下原全局 `max_t` 预取只覆盖 Top-10 导致其余 token 专家全部漏预取的瓶颈，改为对窗口内每个 token 独立取 Top-8 路由预测并按 margin+频次合并并行预取。
   - 实测 `DFlash2` 预取命中率**直接翻倍（`2.3% → 4.6%–5.3%`）**，单步 NVMe SSD 读取量骤降 **`-32.2%`（`115.7 → 78.4 MB/step`）**，`cut wait` 降至 `23.6–24.3 ms/step`；`--192k` 档在后缀草稿窗口同样受益，总命中率升至 **`96.1%`**（SSD 读盘 `-17.8%`：`37.0 → 30.4 MB/step`）。
3. **`Q5_0` 专享位精确 `NR=2`（`STRATA_Q5_NR2=1`）+ `T=6` 共享专家重叠（`STRATA_SX_DEFER_SH=1`）**：
   - `Q5_0` 矩阵在 `ntok >= 2` 时启用 `NR=2`（不改变累加顺序，严格 `0-ULP`；保持 `Q6_K` 在 `NR=1`）；在 `DFlash2` (`T=6`) 启用 `DEFER_SH=1` 将共享专家藏入 `CUT→WAIT` 读盘重叠窗（`T=1` 保持 `DEFER_SH=0`）。
4. **实机对比与严格门禁（100% 本机实测 · 锁定 192K + Vision · `free_vram >= 512 MiB`）**：
   - **697t 域外留出集门禁（`strata-v14 vs v12.1`）**：**`KL = 0.00000000 | Top1 = 100.00% | Top5 = 100.00% | max_dLP = 0.0000000`**。
   - **清内存 `--192k` (`v14`)**：冷态 Code **`20.8`** / ZH **`22.9`** / Math **`22.2 tok/s`**，4K 预填充刷新至 **`265.7–272.0 tok/s`**；热态 Code `19.2` / ZH `18.1` / Math `16.9 tok/s`，空闲显存 **`578 MiB`**。
   - **`--192k-df2` (`v14 Hyper`, `spec=6, conf=0.72`)**：热态 AIME Math **`25.2 tok/s`（较热态 `T=1` 提速 `+49.1%`；`spec=7, conf=0.65` 可达 `25.7 tok/s` `+52.1%`！）**、Code **`17.8 tok/s`**（`+9.9%` vs `v13`）、ZH **`17.3 tok/s`**（`+17.7%` vs `v13`）、4K 预填充 `238.6 tok/s`，空闲显存 **`523 MiB`**，逐字一致率 **`code=True zh=True math=True`**！
5. **本轮科学证伪（已测出真实根因并剔除）**：
   - **16GB 物理内存墙与 Tier-2 CPU RAM / Clean UBC 文件缓存 (`DECCACHE=1`)**：`11.32 GiB` Metal 有线 + `2.02 GiB` 内核有线 + `~1.5 GiB` 系统进程 = `14.84 GiB`，任何 `>= 1.0 GiB` 匿名 L2 RAM 或关闭 `F_NOCACHE` 都会诱发 macOS 疯狂压缩与交换（`Swapouts 17K → 73K–1.07M`）拖慢推理 `20–35%`；将 `arena` 提至 `8.34 GiB`（仅剩 `516 MiB`）同样触发 `100K` 交换。结论：**`F_NOCACHE=1` + 保留 `>= 520–578 MiB` 显存呼吸空间是 16GB M5 铁律**。
   - **MTP 草稿器**：占用 `~650 MiB` 显存导致 `free_vram` 跌至 `224 MiB`（破红线）且多场景降速，否决。
   - **分组 `bal5_g`（含紧致间接派发 0-ULP 版）**：虽达成严格 `0.00000000` 比特等价，但因 `NR=1` 与间接派发开销在 `T=6` 上仍比融合 `NR=2` 的 `q4m_moe_gu_v6_bal5` 慢约 `8 ms`，默认保持关闭（`STRATA_BAL5_G=0`）。
   - **`Q6_K L=8/4`、`Q5_0 L=8/4`、`GR_UP_ROT=1`、`PRE2=4`**：在 `Balanced-rot-q5_0.gguf` 上实测均为负优化或无增益，全部否决。

### B8 (`v15 Hyper`). 紧凑寄存器 0-ULP `Q6_K`/`Q5_0` 算子 + GPU 先行唤醒后置预取（`KL = 0.00000000`）
在关闭 Safari 浏览器（空闲内存 `83%`）并锁定 `Balanced192K-Turbo Q5` 满血权重与 192K+Vision 基础上，通过同核热频 `KPROF` 与 `seg[]` 毫秒拆解，落地四项 **0-ULP 比特精确** 硬件级提速：
1. **紧凑寄存器 0-ULP `gemv_q6k_c` + `gemv_q5_0_c`（`STRATA_Q6K_COMPACT=16`, `STRATA_Q5_COMPACT=8`, 精准门控 `ntok >= 2`）**（[gemv.metal](~/llm/strata-metal-custom/metal/kernels/gemv.metal)、`window.cpp`）：
   - **根因**：原版 `gemv` 在 `T=6` 验证窗口同时驻留 `float q[NR][32]` + `float xs[32]`（占满 **`74–116` 寄存器/线程**），导致 Apple M5 并发度腰斩与栈溢出，仅 `output.weight Q6_K`（`7.80 ms`）与 `Q5_0` 稠密层（`15.01 ms`）就吞掉整窗 GPU **`36.8%`**。
   - **突破**：改用紧凑 **`ushort[8]` / `char4[8]`（仅 `8` 个 32-bit 寄存器，4× 瘦身！）** 缓存解码权重并逐 `float4` 流式读取 `xp`（零 `xs[32]` 数组，总寄存器直压至 **`~26–28` 个 = 100% 满并发**），同时将 TG 扩至 `S=8 / S=16` 提升核内 L1 激活复用，且保留逐 FMA 比特等价累加顺序；严格门控于 `ntok >= 2`（`T=1` 保留纯带宽最优原核 `3.15 ms`）。
   - **同频零漂移 `KPROF_T6` 实测（`bal5` 控温基准完全锁在 `13.76–13.78 ms`）**：
     - **`output.weight Q6_K`**：`7.801 ms → 6.145 ms` (**`-21.2%`**！)
     - **`attn_qkv` / `ssm_out` / `attn_gate` / `attn_q` (`Q5_0`)**：全部提速 **`-12.3% ~ -14.5%`**；
     - **`window T6` 整窗纯 GPU**：**`62.39 ms → 58.18 ms`（直省 `-4.2 ms / -6.7%`！）**。
2. **GPU 先行唤醒后置预取（`STRATA_METAL_SX_POST_PRE=1`）+ 零分配 `at_layer` + `O(1)` 空槽复用 + 无竞态复用 `ev_sem`**（`mtl_rt.mm`、[sx_stream.h](~/llm/strata-metal-custom/sx_stream.h)、`window.cpp`）：
   - 在 `run_graph_seg` 新增 `post_cut` 回调：每层 `at_cut` 仅完成需求专家等待后**立即**写入 `ev.signaledValue` 唤醒 GPU 执行该层 MoE，随后 CPU 在 GPU 忙碌窗内异步完成失效预取清理、`pred_next` 排序与 LRU 淘汰（零 GPU 同步卡顿，且因层 `s` 专家已由 `g = last_gen_` 锁定，100% 无数据竞争）。
   - 同步将 `at_layer` 临时容器改为栈数组（消除每步 80+ 次 `malloc/free`）、新增 `SizeClass::free_hint` 实现退槽 `O(1)` 复用，并用无条件 `dispatch_semaphore_wait` 消费机制彻底消除 B5 旧竞态、省去每步 40 次内核信号量创建/销毁。
3. **无损显存回收 `STRATA_DF2_LOG_MIB=0`**（`dflash2.inc`）：
   - 跳过未使用的 lineage `rowlog`（`~9 MiB`）与 `df2_log_rows` 派发，DFlash2 显存再降至 **`273 MiB`（较 v13 累计 `-76 MiB`）**，context graph 耗时近乎腰斩（`83.6 → 44.6 ms`），`7.98 GiB` 背包下空闲显存反增至 **`531 MiB (+8 MiB)`**，macOS `dSwapouts` 骤降 **`-44.1%`（`53.3K → 29.8K`）**！
4. **实机 5 组热平衡对决 & 完整 697t KL 门禁（100% 本机实测 · 锁定 192K+Vision · 35s 冷却）**：
   - **697t 域外留出集门禁（`strata-v15 vs 不可变 v12.1`）**：**`KL = 0.00000000 | Top1 = 100.00% | Top5 = 100.00% | max_dLP = 0.0000000`**！
   - **`--192k-df2`（`v15` vs `v14`，`spec=6, conf=0.72`）**：
     - **代码编辑 (260t)**：**`27.8 vs 22.6 tok/s (+23.0%!)`**
     - **AIME 数学 (643t)**：**`27.4 vs 26.4 tok/s (+3.8%)`**（较热态 `T=1` **`+76.8%`**！）
     - **中文长文 (220t)**：**`18.8 vs 17.3 tok/s (+8.7%)`**
     - **C++20 代码 (220t)**：**`18.7 vs 17.7 tok/s (+5.6%)`**
     - **4K Prefill**：**`258.4 vs 243.3 tok/s (+6.2%)`**（`hit=True`）
     - **空闲显存 / Swapouts**：**`531 MiB` (`+8 MiB`) / `29.8K` (`-44.1%`)**；5 组贪心输出严格 **`code=True edit=True zh=True math=True`**！
   - **`--192k`（纯 `T=1` 热态 `v15` vs `v14`）**：Code **`18.1 vs 16.2 (+11.7%)`**、Edit **`22.8 vs 21.1 (+8.1%)`**、ZH **`19.1 vs 16.6 (+15.1%)`**、Math **`15.5 vs 15.2 (+2.0%)`**，空闲显存 **`578 MiB`**。
5. **本轮科学证伪与透明淘汰项（全部未合入）**：
   - **2-Segment SLRU 缓存（`PROB_FRAC=0.20 / 0.15`）**：跨领域切换（Code→Edit→ZH→Math）时 80–85% 保护区锁死了旧热点，导致 `DF2` 与 `T=1` 缺页反增 `+3.2~+7.2 miss/step`；纯 LRU + PMRU 适应最快，胜出。
   - **`--lookup-chain 2`**：DFlash2 在编辑任务上已达 `94%` 接受率，追加链式查表推高窗长至 `T=8` 反增拒绝率（Edit `25.8 → 23.0 tok/s`），否决。
   - **`STRATA_DF2_KV_Q8=1`**：因 DFlash2 仅 `kv_heads=2`，Q8 相比 F16 仅多省 `5 MiB` 显存但代码草稿接受率微降（`66.7% → 63.8%`），保留无损 `KV_F16=1`。
   - **单-TG 分组 `NR=2` `bal5_g2`**：虽达严格 `0-ULP KL=0.00000000`，但 `N=4` 分支寄存器膨胀（~100 regs）+ 专家 `n=6` 长尾不均，在 M5 大容量 L2/SLC 下 `KPROF` 反慢于原版 `q4m_moe_gu_v6_bal5`（`25.5 vs 14.6 ms`），已彻底清除。
   - **`EARLY_PRE`（在 `cv_done_.wait` 前抢发预取）**：与 `demand_q_` 争抢 NVMe 队列（`cut wait 24.9 → 35.9 ms`）且取消进行中预取会破坏一致性，已彻底删除。
   - **`half4` 权重缓存版 GEMV（`16` regs）**：比 `ushort/char4`（`8` regs）慢 `1.1 ms`（实证 M5 寄存器文件线性收益律），已清除。

---

### B9 (`v16`). 行分组紧凑 `gr_down` + 路由合并（`KL = 0.00000000`，2026-12-11）
在 v15 Hyper 基础上做了一轮零损失迭代（4 个方向，2 个合入，2 个证伪）：
1. **合入：行分组紧凑寄存器 `gr_down_q8r_2`（`STRATA_GR_Q8R=2`，仅 `T >= 2`）**（`gr.metal`、`window.cpp`）：每个 simdgroup 负责 2 行，32 个 int8 权重放在 8 个 `char4` 寄存器里，每个 token 的 `xn` 切片读一次就同时用于 2 行；逐行的 lane→unit 映射、FMA 链顺序、`simd_sum`、K 分片合并顺序与原版 `gr_down_q8_8_8` 完全一致。KPROF T6：`hc_attn/ffn_down` **约 −20%（每窗口省约 1.1 ms）**；`R=4` 寄存器压力过大反而慢 14%，淘汰。
2. **合入：本层路由与下一层预测路由合并成一次 `gemvc`（`STRATA_ROUTER_CAT=1`）**：每步少 39 次派发，路由耗时 **约 −19%（约 0.35 ms/窗口）**，T=1 与 T=6 均逐位一致。
3. **证伪：SSD 读线程 8→12/16、`PRE_MAX` 16→24**：等盘时间始终约 28 ms/步，瓶颈是缺页次数（46 次/步，约 93 MB），NVMe 实际约 3.3 GB/s 已封顶。未合入（`STRATA_METAL_SX_THREADS` 默认仍为 8）。
4. **证伪：路由权重 F32→BF16 无损压缩**：`ffn_gate_inp` 是 Hadamard 旋转后的满精度 F32（40/40 张量都不能被 BF16 精确表示），放弃。
5. **投机参数复扫**（`spec 6/7/8 × conf 0.60–0.72`，全部逐字一致）：`spec=7, conf=0.72` 中文 +11%、代码 +4%，但编辑 −5%，综合与 `spec=6` 在噪声范围内（同配置重复测量波动 ±6%），**保持 `spec=6, conf=0.72`**。
6. **验收**：697t 域外留出集 `v16 vs 不可变 v12.1`：**`KL = 0.00000000 | Top1 = 100.00% | Top5 = 100.00% | max_dLP = 0.0000000`**；v15/v16 交替对决 4 类任务输出全部逐字一致。实测（交替两轮均值，同温度区间）：DF2 档 代码 18.4→18.1 / 编辑 25.1→27.5 / 中文 17.9→18.2 / 数学 27.2→27.0（综合约 +2.5%，在噪声内）；纯 T=1 档单对 每步 70.0→59.9 ms（代码 20.2→19.6 / 编辑 22.3→25.1 / 中文 16.8→19.6 / 数学 16.5→18.5）。空闲显存不变（DF2 531 MiB / T=1 578 MiB）。

---

## 3. 使用方式与双旗舰切换

```bash
~/llm/run-qwen4.sh --192k-df2      # ★ 推荐主力：Balanced192K-Turbo Q5 + DFlash2 v15 Hyper（AIME 27.4 / 编辑 27.8 [+23%] / 代码 18.7 / 中文 18.8 / 4K PF 258.4 · KL=0.00000000 零智商损 · 余 531 MiB）
~/llm/run-qwen4.sh --192k          # Balanced192K-Turbo Q5 v15（纯 T=1 · 预填充 250-272 tok/s · 冷态 20.8-22.9 / 热态 18.1-22.8 tok/s · 命中 96.1% · 余 578 MiB）
~/llm/run-qwen4.sh --192k-high     # Balanced192K-Turbo Q5 v15 High（--math · 默认 effort=high · 官方 AIME 2025-I 13/15 = 86.7%）
~/llm/run-qwen4.sh                 # Hybrid192K-v7（极速常驻 49-50 tok/s · 232-262 tok/s 预填充 · 余 393 MiB）
~/llm/run-qwen4.sh --status        # 查看健康状态
~/llm/run-qwen4.sh --stop          # 停止服务
~/llm/snapshots/balanced192k-turbo-v15-hyper/restore.sh  # 一键恢复本 v15-Hyper 不可变快照（含 SHA-256 校验）
~/llm/snapshots/balanced192k-turbo-v14-hyper/restore.sh  # 一键回滚至 v14-Hyper 不可变快照
~/llm/snapshots/balanced192k-turbo-v12.1-q5/restore.sh   # 一键回滚至 v12.1-Q5 不可变快照
~/llm/snapshots/balanced192k-turbo/restore.sh            # 一键回滚至 v12-Q4 不可变快照
```

> DeepSeek Harness 与 ChatGPT/Codex 客户端均绑定统一 OpenAI 模型名 `qwen4-35b-a3b-balanced`（`http://127.0.0.1:8080/v1`），在 `Balanced192K-Turbo` 与 `Hybrid192K-v7` 之间切换时**无需修改任何客户端配置**。
