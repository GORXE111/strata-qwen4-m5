#!/usr/bin/env python3
"""Release figures for strata-qwen4-m5 (one consistent set): hero, benchmarks, speed, memory.
All numbers are measured on a MacBook Air M5 (16 GB, 10-core GPU) with strata v16; see docs/PLAN-balanced192k-turbo.md.
Usage: python make_figures.py [out_dir]   (needs matplotlib + numpy)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets")
os.makedirs(OUT, exist_ok=True)

# ---- one palette / type scale for the whole set ----
INK, SUB, GRID, BG, CARD = "#0F172A", "#475569", "#E2E8F0", "#FFFFFF", "#F8FAFC"
ACCENT, ACCENT2, REF, WARM = "#4F46E5", "#0EA5E9", "#94A3B8", "#F59E0B"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False})
W, DPI = 16, 150
FOOT = "MacBook Air M5 · 16 GB unified memory · 10-core GPU · fanless · strata v16 · measured"

def frame(fig, title, subtitle):
    fig.patch.set_facecolor(BG)
    fig.text(0.04, 0.93, title, fontsize=26, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.04, 0.865, subtitle, fontsize=14, color=SUB, ha="left", va="center")
    fig.text(0.04, 0.035, FOOT, fontsize=10.5, color=REF, ha="left", va="center")

def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=DPI, facecolor=BG)
    plt.close(fig)
    print("wrote", p)

# ---------------- 1. hero ----------------
def hero():
    fig = plt.figure(figsize=(W, 6.2))
    fig.patch.set_facecolor(BG)
    fig.text(0.04, 0.83, "Qwen4-35B-A3B on a 16 GB MacBook Air", fontsize=34, fontweight="bold", color=INK, va="center")
    fig.text(0.04, 0.715, "Full 22.6 GB expert set · 192K context · vision · zero-loss speculative decoding",
             fontsize=17, color=SUB, va="center")
    tiles = [("192K", "context + image input"), ("90.4%", "6-axis benchmark average"), ("KL = 0", "quality loss vs reference"),
             ("27 tok/s", "math decode (DFlash2)"), ("268 tok/s", "4K prefill"), ("531 MiB", "GPU memory left free")]
    n = len(tiles); x0, gap, y, h = 0.04, 0.012, 0.18, 0.40
    w = (0.92 - gap * (n - 1)) / n
    for i, (big, small) in enumerate(tiles):
        x = x0 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018", transform=fig.transFigure,
                                          facecolor=CARD, edgecolor=GRID, linewidth=1.2))
        fig.patches.append(FancyBboxPatch((x, y + h - 0.012), w, 0.012, boxstyle="square,pad=0", transform=fig.transFigure,
                                          facecolor=ACCENT if i % 2 == 0 else ACCENT2, edgecolor="none"))
        fig.text(x + w / 2, y + h * 0.58, big, fontsize=30, fontweight="bold", color=INK, ha="center", va="center")
        fig.text(x + w / 2, y + h * 0.24, small, fontsize=12, color=SUB, ha="center", va="center", wrap=True)
    fig.text(0.04, 0.07, FOOT, fontsize=10.5, color=REF, va="center")
    save(fig, "hero.png")

# ---------------- 2. benchmarks ----------------
AXES = ["GPQA Diamond", "AIME 2025-I", "LiveCodeBench", "LiveBench\nreasoning + language", "Agent /\nengineering", "192K needle +\nchart QA"]
OURS = [86.7, 86.7, 80.0, 100.0, 88.9, 100.0]
COUNTS = ["26/30", "13/15", "12/15", "16/16", "8/9", "9/9"]
BF16 = {0: 86.9, 1: 93.3, 2: 76.3}

def benchmarks():
    fig = plt.figure(figsize=(W, 8.8))
    frame(fig, "Benchmarks: full-model quality on 16 GB", "Same questions as the official suite · 6-axis average 90.4% · orange = BF16 model-card score where published")
    ax = fig.add_axes([0.08, 0.17, 0.32, 0.56], polar=True)
    ang = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False).tolist()
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_ylim(0, 105); ax.set_yticks([25, 50, 75, 100]); ax.set_yticklabels(["", "50", "", "100"], color=REF, fontsize=10)
    ax.set_xticks(ang); ax.set_xticklabels(AXES, fontsize=12, color=INK); ax.tick_params(axis="x", pad=18)
    ax.grid(color=GRID, linewidth=1); ax.spines["polar"].set_color(GRID)
    v = OURS + OURS[:1]; a2 = ang + ang[:1]
    ax.fill(a2, v, color=ACCENT, alpha=0.14); ax.plot(a2, v, color=ACCENT, linewidth=2.6, marker="o", markersize=6)
    ax.scatter([ang[i] for i in BF16], list(BF16.values()), s=70, marker="D", color=WARM, zorder=5)
    bx = fig.add_axes([0.58, 0.15, 0.36, 0.62])
    labels = [l.replace("\n", " ") for l in AXES]
    y = np.arange(len(labels))[::-1]
    bx.barh(y, OURS, height=0.56, color=ACCENT, alpha=0.92)
    for i, (yy, val, c) in enumerate(zip(y, OURS, COUNTS)):
        bx.text(2.5, yy, f"{val:.1f}%", color="white", fontsize=12.5, fontweight="bold", ha="left", va="center")
        bx.text(103, yy, c, color=SUB, fontsize=11.5, ha="left", va="center")
        if i in BF16:
            bx.plot([BF16[i], BF16[i]], [yy - 0.38, yy + 0.38], color=WARM, linewidth=3, solid_capstyle="butt")
            bx.text(BF16[i], yy + 0.42, f"BF16 {BF16[i]:.1f}", color=WARM, fontsize=10, ha="center", va="bottom")
    bx.set_yticks(y); bx.set_yticklabels(labels, fontsize=12, color=INK)
    bx.set_xlim(0, 112); bx.set_xticks([0, 25, 50, 75, 100]); bx.xaxis.grid(True, color=GRID); bx.set_axisbelow(True)
    bx.set_xlabel("score (%)")
    save(fig, "benchmarks.png")

# ---------------- 3. speed ----------------
TASKS = ["Math (AIME)", "Code edit", "New code (C++)", "Chinese prose"]
DF2 = [27.2, 26.4, 18.1, 18.6]
T1 = [18.5, 25.1, 19.6, 19.6]
ACC = ["89%", "92%", "66%", "51%"]

def speed():
    fig = plt.figure(figsize=(W, 7.6))
    frame(fig, "Speed: decode and prefill", "DFlash2 drafts are verified by the full model (greedy output byte-identical) · it pays off where the draft acceptance is high")
    ax = fig.add_axes([0.06, 0.14, 0.52, 0.64])
    x = np.arange(len(TASKS)); w = 0.36
    b1 = ax.bar(x - w / 2, DF2, w, color=ACCENT, label="DFlash2 mode (default)")
    b2 = ax.bar(x + w / 2, T1, w, color=ACCENT2, label="plain mode (--192k)")
    for b, v in list(zip(b1, DF2)) + list(zip(b2, T1)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=12, color=INK, fontweight="bold")
    for xi, a in zip(x, ACC):
        ax.text(xi - w / 2, 1.0, f"accept {a}", ha="center", va="bottom", fontsize=9.5, color="white", rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(TASKS, fontsize=12.5, color=INK)
    ax.set_ylabel("decode tokens / s"); ax.set_ylim(0, 33); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=11.5)
    ax.set_title("Decode", loc="left", fontsize=15, color=INK, fontweight="bold", pad=10)
    px = fig.add_axes([0.66, 0.14, 0.30, 0.64])
    pl = ["4K prompt", "11K prompt", "32K prompt", "64K prompt"]
    pv = [268.6, 245.7, 256.7, 265.4]
    bars = px.barh(np.arange(4)[::-1], pv, height=0.56, color=ACCENT)
    for b, v in zip(bars, pv):
        px.text(v - 6, b.get_y() + b.get_height() / 2, f"{v:.0f}", color="white", fontsize=12, fontweight="bold", ha="right", va="center")
    px.set_yticks(np.arange(4)[::-1]); px.set_yticklabels(pl, fontsize=12.5, color=INK)
    px.set_xlim(0, 300); px.set_xlabel("prefill tokens / s"); px.xaxis.grid(True, color=GRID); px.set_axisbelow(True)
    px.set_title("Prefill", loc="left", fontsize=15, color=INK, fontweight="bold", pad=10)
    save(fig, "speed.png")

# ---------------- 4. memory ----------------
def memory():
    fig = plt.figure(figsize=(W, 7.6))
    frame(fig, "How 22.6 GB of experts fit in 16 GB", "The hottest experts live in a GPU arena; the rest stream from the internal SSD on demand (93–97% of expert reads hit memory)")
    parts = [("Expert arena", "7.98 GiB · 4,471 of 10,240 experts", 7.98, ACCENT), ("Dense weights", "1.78 GiB", 1.78, ACCENT2),
             ("192K KV cache", "1.10 GiB", 1.10, "#22C55E"), ("DFlash2 drafter", "0.27 GiB", 0.27, WARM),
             ("Scratch", "0.19 GiB", 0.19, "#A855F7"), ("Free", "0.52 GiB", 0.52, "#CBD5E1")]
    ax = fig.add_axes([0.04, 0.60, 0.92, 0.10])
    left = 0
    for name, val, v, c in parts:
        ax.barh(0, v, left=left, color=c, height=1.0, edgecolor="white", linewidth=2)
        if v > 1.5:
            ax.text(left + v / 2, 0, f"{name}  {val}", ha="center", va="center", color="white", fontsize=12.5, fontweight="bold")
        left += v
    ax.set_xlim(0, left); ax.set_ylim(-0.5, 0.5); ax.axis("off")
    fig.text(0.04, 0.735, "GPU working set: 11.8 GiB of the ≈ 12.7 GB Metal budget (macOS and apps use the rest of the 16 GB)",
             fontsize=12, color=SUB, va="center")
    cw = 0.92 / len(parts)
    for i, (name, val, v, c) in enumerate(parts):
        x = 0.04 + i * cw
        fig.patches.append(FancyBboxPatch((x, 0.505), 0.014, 0.03, boxstyle="round,pad=0,rounding_size=0.004",
                                          transform=fig.transFigure, facecolor=c, edgecolor="none"))
        fig.text(x + 0.020, 0.528, name, fontsize=12, fontweight="bold", color=INK, va="center")
        fig.text(x + 0.020, 0.497, val.split(" · ")[0], fontsize=11, color=SUB, va="center")
    fy, fh = 0.12, 0.22
    boxes = [("Internal SSD", "22.6 GB Balanced experts\n+ 20 GB per-layer embeddings", 0.04),
             ("GPU expert arena", "8 GB · LRU · prefetch of the\nnext layer's predicted experts", 0.37),
             ("Metal kernels", "exact FP32 math (KL = 0)\n192K context · vision", 0.70)]
    for t, sub, x in boxes:
        fig.patches.append(FancyBboxPatch((x, fy), 0.26, fh, boxstyle="round,pad=0,rounding_size=0.015", transform=fig.transFigure,
                                          facecolor=CARD, edgecolor=GRID, linewidth=1.2))
        fig.text(x + 0.13, fy + fh * 0.70, t, fontsize=15, fontweight="bold", color=INK, ha="center", va="center")
        fig.text(x + 0.13, fy + fh * 0.32, sub, fontsize=11.5, color=SUB, ha="center", va="center")
    for x0, label in ((0.30, "miss: ≈ 0.6 ms per 2 MB expert"), (0.63, "hit: read in place")):
        fig.patches.append(matplotlib.patches.FancyArrowPatch((x0 + 0.008, fy + fh / 2), (x0 + 0.062, fy + fh / 2), transform=fig.transFigure,
                                                              arrowstyle="-|>", mutation_scale=22, color=ACCENT, linewidth=2.2))
        fig.text(x0 + 0.035, fy + fh + 0.03, label, fontsize=10.5, color=REF, ha="center", va="center")
    save(fig, "memory.png")

hero(); benchmarks(); speed(); memory()
