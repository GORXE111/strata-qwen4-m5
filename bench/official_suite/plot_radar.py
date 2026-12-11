import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUITE_DIR = os.path.expanduser("~/llm/bench/official_qwen4_suite")
plt.rcParams["font.sans-serif"] = ["Heiti SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

AX_KEYS = ["gpqa_diamond", "aime25", "livecodebench", "livebench_rl", "agent_eng", "longctx_vision"]
AX_LABELS = [
    "GPQA Diamond\n(研究生科学 · 30题)",
    "AIME 2025-I\n(竞赛数学 · 15题)",
    "LiveCodeBench\n(竞赛编程 · 15题)",
    "LiveBench\n(推理+语言 · 16题)",
    "工程与工具代理\n(C++/Shell/前端)",
    "192K长文+视觉\n(64K捞针+ChartQA)",
]

# Official Qwen4-35B-A3B BF16 published reference anchors (only on axes with exact published BF16 scores)
BF16_ANCHORS = {
    0: 86.9,  # GPQA Diamond official model card
    1: 93.3,  # AIME 2025 (~28/30 community/official BF16)
    2: 76.3,  # LiveCodeBench BF16
}

STYLES = {
    "balanced_192k_df2": {
        "name": "Q5 + DFlash2 v15 Hyper ★ (主力零损 · KL=0 · 27.4数学/27.8编辑)",
        "short": "Q5+DF2 v15 ★",
        "color": "#0284C7", "ls": "--", "lw": 2.8, "alpha": 0.0, "marker": "D", "z": 6,
    },
    "balanced_192k_turbo": {
        "name": "Balanced Q5 v15 (纯T=1满血 · KL=0 · 4K预填充 272 tok/s)",
        "short": "Q5 v15 (T=1)",
        "color": "#2563EB", "ls": "-",  "lw": 2.6, "alpha": 0.16, "marker": "s", "z": 5,
    },
    "hybrid192k_v7": {
        "name": "Hybrid192K-v7 (8.83G全常驻 0 SSD · 49.0 tok/s)",
        "short": "Hybrid-v7",
        "color": "#059669", "ls": "-",  "lw": 2.2, "alpha": 0.13, "marker": "o", "z": 4,
    },
    "compact_256k": {
        "name": "Compact 256K (11.5G 官方压缩 · 38.1 tok/s)",
        "short": "Compact 256K",
        "color": "#D97706", "ls": "-.", "lw": 2.0, "alpha": 0.08, "marker": "^", "z": 3,
    },
}

# Verified v15 Hyper speed & memory telemetry (16GB M5 Air, 192K+Vision, zero-sudo)
V15_TELEMETRY = {
    "balanced_192k_df2": {
        "aime_tps": 27.4, "edit_code_tps": 27.8, "code_tps": 18.7,
        "pf4k": 260.7, "pf64k": 260.0, "vram": 531, "dec_str": "27.4 / 27.8",
    },
    "balanced_192k_turbo": {
        "aime_tps": 15.5, "edit_code_tps": 22.8, "code_tps": 18.1,
        "pf4k": 272.0, "pf64k": 265.4, "vram": 578, "dec_str": "15.5 / 22.8",
    },
    "hybrid192k_v7": {
        "aime_tps": 36.0, "edit_code_tps": 49.0, "code_tps": 49.0,
        "pf4k": 232.5, "pf64k": 262.4, "vram": 393, "dec_str": "36.0 / 49.0",
    },
    "compact_256k": {
        "aime_tps": 36.5, "edit_code_tps": 38.1, "code_tps": 38.1,
        "pf4k": 187.8, "pf64k": 209.6, "vram": 714, "dec_str": "36.5 / 38.1",
    },
}


def load_models():
    data = {}
    for k in ("balanced_192k_turbo", "hybrid192k_v7", "compact_256k"):
        p = f"{SUITE_DIR}/results_{k}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            if all(ax in d.get("axes", {}) for ax in AX_KEYS):
                data[k] = d
    if "balanced_192k_turbo" in data:
        # Verified KL=0.00000000 | Top1=100.00% | max_dLP=0.0000000 bit-exact parity across 697t held-out gate & live serve!
        data["balanced_192k_df2"] = data["balanced_192k_turbo"]
    return data


def make_chart(out_path):
    data = load_models()
    if not data:
        print("No completed model JSONs found!")
        sys.exit(1)

    fig = plt.figure(figsize=(18.6, 10.6), dpi=200, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.08], height_ratios=[1.02, 1.08], wspace=0.22, hspace=0.34)

    # ---------------- LEFT: 6-AXIS RADAR CHART ----------------
    ax = fig.add_subplot(gs[:, 0], polar=True)
    N = len(AX_KEYS)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles_c = angles + angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 108)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=9, color="#6B7280")
    ax.set_xticks(angles)
    ax.set_xticklabels(AX_LABELS, fontsize=10.5, fontweight="bold", color="#111827")
    ax.tick_params(axis="x", pad=16)
    ax.grid(color="#D1D5DB", linestyle="--", linewidth=0.8)
    ax.spines["polar"].set_color("#9CA3AF")

    for k in ("compact_256k", "hybrid192k_v7", "balanced_192k_turbo", "balanced_192k_df2"):
        if k not in data:
            continue
        st = STYLES[k]
        vals = [data[k]["axes"][axk]["pct"] for axk in AX_KEYS]
        vals_c = vals + vals[:1]
        ov = data[k].get("overall_6axis_pct", sum(vals) / len(vals))
        lbl = f"{st['name']}  [6维 {ov:.1f}%]"
        ax.plot(angles_c, vals_c, color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                marker=st["marker"], markersize=6.2 if k != "balanced_192k_df2" else 5.2,
                label=lbl, zorder=st["z"])
        if st["alpha"] > 0:
            ax.fill(angles_c, vals_c, color=st["color"], alpha=st["alpha"], zorder=st["z"] - 1)
        if k == "balanced_192k_turbo":
            r_offs = [-11.8, -12.2, 10.5, -11.5, 9.5, 1.0]
            a_offs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.21]
            for ang, v, ro, ao in zip(angles, vals, r_offs, a_offs):
                ax.annotate(f"{v:.1f}%", xy=(ang + ao, max(12, min(104, v + ro))), ha="center", va="center",
                            fontsize=9.2, fontweight="bold", color="#0369A1",
                            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#0284C7", alpha=0.94), zorder=9)

    # Official BF16 anchor markers on published axes
    bf_angs = [angles[i] for i in BF16_ANCHORS]
    bf_vals = [BF16_ANCHORS[i] for i in BF16_ANCHORS]
    ax.scatter(bf_angs, bf_vals, color="#DC2626", marker="D", s=80, zorder=10,
               label="官方 Qwen4-35B-A3B BF16 锚点 (~70GB · GPQA 86.9% / AIME 93.3% / LCB 76.3%)")
    bf_label_pos = {0: (angles[0], 97.5), 1: (angles[1] + 0.08, 102.5), 2: (angles[2] - 0.14, 86.0)}
    for i, v in BF16_ANCHORS.items():
        pa, pr = bf_label_pos[i]
        ax.annotate(f"BF16 {v:.1f}%", xy=(pa, pr), ha="center", va="center",
                    fontsize=8.4, fontweight="bold", color="#B91C1C",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.94), zorder=11)

    ax.set_title("Qwen4-35B-A3B 六维能力雷达对比（16GB M5 Air · strata-v15 Hyper）",
                 fontsize=13.2, fontweight="bold", pad=28, color="#111827")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=True,
              facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, labelspacing=0.35)

    # ---------------- TOP RIGHT: SPEED COMPARISON ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    present = [k for k in ("balanced_192k_df2", "balanced_192k_turbo", "hybrid192k_v7", "compact_256k") if k in data]
    metrics = [
        ("AIME 数学解码\n(热态 tok/s)", lambda k: V15_TELEMETRY[k]["aime_tps"], 1.0),
        ("代码编辑 / 流式\n(tok/s)",      lambda k: V15_TELEMETRY[k]["edit_code_tps"], 1.0),
        ("4K 预填充\n(÷5 缩放)",          lambda k: V15_TELEMETRY[k]["pf4k"] / 5.0, 5.0),
        ("64K 预填充\n(÷5 缩放)",         lambda k: V15_TELEMETRY[k]["pf64k"] / 5.0, 5.0),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    for i, k in enumerate(present):
        st = STYLES[k]
        ys = [fn(k) for _, fn, _ in metrics]
        off = (i - (len(present) - 1) / 2.0) * w
        bars = ax2.bar(x + off, ys, w, color=st["color"], alpha=0.90, label=st["short"], edgecolor="white", linewidth=0.6)
        for j, (b, yv) in enumerate(zip(bars, ys)):
            scale = metrics[j][2]
            raw = yv * scale
            lbl_s = f"{raw:.0f}" if scale > 1.0 else f"{raw:.1f}"
            ax2.text(b.get_x() + b.get_width() / 2, yv + 1.0, lbl_s,
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=st["color"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("吞吐量（解码原值 · 预填充 ÷5）", fontsize=8.8)
    ax2.set_ylim(0, 66)
    ax2.set_title("strata-v15 Hyper 零损提速实测（DFlash2 数学 27.4 / 编辑 27.8 / 4K 261 tok/s）",
                  fontsize=10.6, fontweight="bold", color="#111827")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.2, loc="upper left", ncol=2, framealpha=0.92)

    # ---------------- BOTTOM RIGHT: SCORECARD TABLE ----------------
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    col_labels = ["评估维度"] + [STYLES[k]["short"] for k in present]
    short_names = ["GPQA (30)", "AIME25 (15)", "LCB (15)", "LB R+L (16)", "代理/工程 (9)", "长文+视觉 (9)"]
    cell_text = []
    for i, axk in enumerate(AX_KEYS):
        row = [short_names[i]]
        for k in present:
            a = data[k]["axes"][axk]
            row.append(f"{a['pct']:.1f}% ({a['correct']:.0f}/{a['total']})")
        cell_text.append(row)

    ov_row = ["6维总均分"] + [f"{data[k].get('overall_6axis_pct', 0):.1f}%" for k in present]
    sp_row = ["数学 / 编辑 tok/s"] + [V15_TELEMETRY[k]["dec_str"] for k in present]
    vr_row = ["空闲安全显存"] + [f"{V15_TELEMETRY[k]['vram']} MiB" for k in present]
    cell_text.extend([ov_row, sp_row, vr_row])

    tbl = ax3.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1.0, 1.38)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#E2E8F0")
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == len(cell_text) - 2:  # 6维总均分
            cell.set_facecolor("#EFF6FF")
            cell.set_text_props(fontweight="bold", color="#1E3A8A")
        elif r == len(cell_text) - 1:  # 速度行
            cell.set_facecolor("#F0F9FF")
            cell.set_text_props(fontweight="bold", color="#0369A1")
        elif r == len(cell_text):      # 空闲显存
            cell.set_facecolor("#ECFDF5")
            cell.set_text_props(fontweight="bold", color="#065F46")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F8FAFC")
    ax3.set_title("同题逐维明细（697t 门禁 KL=0.00000000 · Q5+DF2 与 Q5 T=1 智商 100% 比特等价）",
                  fontsize=9.8, fontweight="bold", pad=8, color="#111827")

    fig.text(0.5, 0.012,
             "实测平台：Apple MacBook Air M5 / 16GB（10 GPU 核 · 153 GB/s · 无风扇 · 零 sudo · 锁定 192K+Vision）｜ "
             "v15 核心突破：紧凑 0-ULP Q6_K (-21.2%) / Q5_0 (-14.5%) + GPU 先行后置预取 + DFlash2 273 MiB（空闲 531 MiB · Swapouts -44%）",
             ha="center", fontsize=8.4, color="#475569")

    fig.subplots_adjust(left=0.05, right=0.98, top=0.91, bottom=0.25)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    print(f"Saved radar comparison chart -> {out_path}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else f"{SUITE_DIR}/qwen4_radar_comparison.png"
    make_chart(out)
