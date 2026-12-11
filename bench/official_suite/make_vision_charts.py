import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.expanduser("~/llm/bench/official_qwen4_suite/vision_charts")
os.makedirs(OUT, exist_ok=True)
meta = []

# Chart 1: Bar chart - find exact difference between highest and lowest
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
cats = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
vals = [42, 78, 31, 95, 64]
bars = ax.bar(cats, vals, color=["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 2, str(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_ylim(0, 112); ax.set_ylabel("Throughput (MB/s)"); ax.set_title("Storage Subsystem Throughput Comparison")
ax.grid(axis="y", linestyle="--", alpha=0.4)
p1 = f"{OUT}/chart1_bar.png"; fig.tight_layout(); fig.savefig(p1); plt.close(fig)
meta.append({
    "id": "chart1_bar", "path": p1,
    "question": "Look at the bar chart. What is the exact difference between the highest throughput value and the lowest throughput value? Put ONLY the final integer inside \\boxed{}.",
    "answer": "64"
})

# Chart 2: Multi-line chart - exact year where Series B overtakes Series A
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
yrs = [2020, 2021, 2022, 2023, 2024, 2025]
sa = [50, 58, 65, 70, 74, 77]
sb = [30, 42, 56, 73, 88, 102]
ax.plot(yrs, sa, marker="o", linewidth=2.5, label="Model A", color="#1f77b4")
ax.plot(yrs, sb, marker="s", linewidth=2.5, label="Model B", color="#d62728")
for x, y in zip(yrs, sa): ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color="#1f77b4")
for x, y in zip(yrs, sb): ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, color="#d62728")
ax.set_ylim(15, 118); ax.set_xlabel("Year"); ax.set_ylabel("Accuracy Score"); ax.set_title("Annual Benchmark Progression")
ax.legend(loc="upper left"); ax.grid(True, linestyle="--", alpha=0.4)
p2 = f"{OUT}/chart2_line.png"; fig.tight_layout(); fig.savefig(p2); plt.close(fig)
meta.append({
    "id": "chart2_line", "path": p2,
    "question": "According to the line chart, in which exact year did Model B first achieve a higher score than Model A? Put ONLY the 4-digit year inside \\boxed{}.",
    "answer": "2023"
})

# Chart 3: Grouped bar chart - sum of Q3 across two regions
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
qs = ["Q1", "Q2", "Q3", "Q4"]
na = [120, 145, 168, 190]
eu = [95, 110, 137, 152]
x = np.arange(len(qs)); w = 0.35
b1 = ax.bar(x - w/2, na, w, label="North America", color="#2a9d8f")
b2 = ax.bar(x + w/2, eu, w, label="Europe", color="#e76f51")
for b, v in zip(b1, na): ax.text(b.get_x()+b.get_width()/2, v+3, str(v), ha="center", fontsize=9, fontweight="bold")
for b, v in zip(b2, eu): ax.text(b.get_x()+b.get_width()/2, v+3, str(v), ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(qs); ax.set_ylim(0, 225); ax.set_ylabel("Revenue ($M)"); ax.set_title("Quarterly Regional Revenue")
ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.4)
p3 = f"{OUT}/chart3_grouped.png"; fig.tight_layout(); fig.savefig(p3); plt.close(fig)
meta.append({
    "id": "chart3_grouped", "path": p3,
    "question": "From the grouped bar chart, what is the combined total revenue ($M) of North America and Europe in Q3? Put ONLY the final integer inside \\boxed{}.",
    "answer": "305"
})

# Chart 4: Horizontal bar chart - percentage share calculation
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
items = ["KV Cache", "Dense Weights", "MoE Experts", "Runtime Scratch"]
mb = [1200, 1500, 9000, 300]
y = np.arange(len(items))
bars = ax.barh(y, mb, color=["#636EFA", "#EF553B", "#00CC96", "#AB63FA"])
for b, v in zip(bars, mb): ax.text(v + 150, b.get_y() + b.get_height()/2, f"{v} MiB", va="center", fontsize=10, fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(items); ax.set_xlim(0, 11200); ax.set_xlabel("Memory (MiB)"); ax.set_title("GPU Memory Breakdown (Total = 12000 MiB)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
p4 = f"{OUT}/chart4_hbar.png"; fig.tight_layout(); fig.savefig(p4); plt.close(fig)
meta.append({
    "id": "chart4_hbar", "path": p4,
    "question": "Based on the GPU Memory Breakdown chart, what percentage of the total 12000 MiB is occupied by MoE Experts? Put ONLY the integer percentage (without % sign) inside \\boxed{}.",
    "answer": "75"
})

# Chart 5: Stacked bar chart - exact value of top segment
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
nodes = ["Node 1", "Node 2", "Node 3", "Node 4"]
cpu = np.array([25, 40, 35, 30])
gpu = np.array([55, 45, 60, 50])
net = np.array([15, 22, 18, 28])
ax.bar(nodes, cpu, label="CPU", color="#457b9d")
ax.bar(nodes, gpu, bottom=cpu, label="GPU", color="#e63946")
ax.bar(nodes, net, bottom=cpu+gpu, label="Network", color="#f4a261")
for i in range(len(nodes)):
    ax.text(i, cpu[i]/2, str(cpu[i]), ha="center", va="center", color="white", fontweight="bold")
    ax.text(i, cpu[i]+gpu[i]/2, str(gpu[i]), ha="center", va="center", color="white", fontweight="bold")
    ax.text(i, cpu[i]+gpu[i]+net[i]/2, str(net[i]), ha="center", va="center", color="black", fontweight="bold")
ax.set_ylim(0, 135); ax.set_ylabel("Latency (ms)"); ax.set_title("End-to-End Request Latency Breakdown")
ax.legend(loc="upper left"); ax.grid(axis="y", linestyle="--", alpha=0.4)
p5 = f"{OUT}/chart5_stacked.png"; fig.tight_layout(); fig.savefig(p5); plt.close(fig)
meta.append({
    "id": "chart5_stacked", "path": p5,
    "question": "According to the stacked bar chart, what is the total end-to-end latency (CPU + GPU + Network, in ms) for Node 3? Put ONLY the final integer inside \\boxed{}.",
    "answer": "113"
})

open(f"{OUT}/charts.json", "w").write(json.dumps(meta, indent=2))
print(f"Generated {len(meta)} vision charts in {OUT}")
