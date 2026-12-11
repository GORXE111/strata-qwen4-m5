import json, os

SUITE_DIR = os.path.expanduser("~/llm/bench/official_qwen4_suite")
OUT_HTML = f"{SUITE_DIR}/qwen4_radar_comparison.html"

def load(name):
    return json.load(open(f"{SUITE_DIR}/results_{name}.json"))

bal_turbo = load("balanced_192k_turbo")
bal_v11   = load("balanced_192k_v11")
hyb_v7    = load("hybrid192k_v7")
comp_256k = load("compact_256k")

def extract_items(d):
    ax = d["axes"]
    return {
        "gpqa_diamond": [{"idx": x["idx"]+1, "s": x["score"], "ct": x.get("ct",0), "dt": x.get("dt",0)} for x in ax["gpqa_diamond"].get("items", [])],
        "aime25":       [{"idx": x["idx"]+1, "s": x["score"], "ct": x.get("ct",0), "dt": x.get("dt",0)} for x in ax["aime25"].get("items", [])],
        "livecodebench":[{"idx": x["idx"]+1, "title": x.get("title",""), "s": x["score"], "ct": x.get("ct",0), "dt": x.get("dt",0)} for x in ax["livecodebench"].get("items", [])],
        "livebench_rl": [{"cat": x.get("cat",""), "idx": x["idx"]+1, "s": x["score"], "ct": x.get("ct",0), "dt": x.get("dt",0)} for x in ax["livebench_rl"].get("items", [])],
        "agent_eng":    {"game_cpp": ax["agent_eng"].get("game_cpp"), "terminal": ax["agent_eng"].get("terminal"), "design": ax["agent_eng"].get("design")},
        "longctx_vision": {
            "needles": ax["longctx_vision"].get("needles", []),
            "vision":  ax["longctx_vision"].get("vision", []),
        }
    }

PAYLOAD = {
    "axes": [
        {"key": "gpqa_diamond",   "short": "GPQA Diamond",  "zh": "研究生科学 (30题)",   "bf16": 86.9, "bf16_note": "官方 Model Card BF16 公布值"},
        {"key": "aime25",         "short": "AIME 2025-I",   "zh": "竞赛数学 (15题)",     "bf16": 93.3, "bf16_note": "官方 BF16 与 Turbo Q5/DF2 均按官方 effort=high/32K；v11/Hybrid/Compact 为 effort=medium/8K/480s"},
        {"key": "livecodebench",  "short": "LiveCodeBench", "zh": "竞赛编程 (15题)",     "bf16": 76.3, "bf16_note": "官方 Model Card BF16 公布值"},
        {"key": "livebench_rl",   "short": "LiveBench R+L", "zh": "推理+语言 (16题)",    "bf16": None, "bf16_note": "本地实测子集（推理 8 + 语言 8）"},
        {"key": "agent_eng",      "short": "工程与工具代理", "zh": "C++20/Shell/前端 (9)", "bf16": None, "bf16_note": "本地沙箱真实编译/执行评测"},
        {"key": "longctx_vision", "short": "192K长文+视觉",  "zh": "64K捞针+ChartQA (9)",  "bf16": None, "bf16_note": "4K/11K/32K/64K 捞针 + 5 张图表视觉问答"},
    ],
    "models": [
        {
            "id": "official_bf16",
            "name": "官方 Qwen4-35B-A3B BF16（官模锚点）",
            "short": "官方 BF16 锚点",
            "tag": "云端 70 GB 满血参考",
            "color": "#DC2626",
            "fill": "rgba(220,38,38,0.08)",
            "dash": "6,4",
            "isOfficial": True,
            "ctx": "256K",
            "size": "~70 GB",
            "disk": "~70 GB",
            "vram": None,
            "mem": None,
            "ssd": "云端全显存",
            "kl": "0.0000 (锚点)",
            "overall": None,
            "cmd": "官方发布 BF16 参考（无法塞入 16GB 本机）",
            "scores": [86.9, 93.3, 76.3, None, None, None],
            "counts": ["官方公布", "官方公布 (~28/30)", "官方公布", "未公布同子集", "本地沙箱未测", "本地子集未测"],
            "speed": {
                "dec_math": None, "dec_code": None, "dec_zh": None,
                "dec_cool": None, "dec_hot": None,
                "pf_4k": None, "pf_11k": None, "pf_32k": None, "pf_64k": None, "pf_69k_div": None
            },
            "details": None
        },
        {
            "id": "balanced_192k_df2",
            "name": "Balanced192K-Turbo Q5 + DFlash2 v15 Hyper（当前主力 ★）",
            "short": "Q5 + DFlash2 v15 ★",
            "tag": "KL=0.00000000 零损投机 · 紧凑0-ULP Q6K/Q5 + GPU先行后置预取 + 273M DF2",
            "color": "#0284C7",
            "fill": "rgba(2,132,199,0.14)",
            "dash": "5,2",
            "isOfficial": False,
            "ctx": "192K + Vision",
            "size": "22.84 GB (7.98G L1 + 273M DF2)",
            "disk": "23.8 GiB (strata 21G + Q5 2.6G + DF2 212M)",
            "vram": 531,
            "mem": {"arena": 7.98, "dense": 1.78, "kv": 1.10, "df2": 0.27, "scratch": 0.19, "free": 0.52},
            "ssd": "93.5%–93.9% 命中 · 78–92 MB/步 · Swapouts -44.1%",
            "kl": "0.0207 (vs v12.1 KL=0.00000000)",
            "overall": 90.4,
            "cmd": "~/llm/run-qwen4.sh --192k-df2",
            "scores": [86.67, 86.67, 80.0, 100.0, 88.89, 100.0],
            "counts": [
                "26/30 (KL=0.00000000 零损等价)",
                "13/15 (AIME 89.3%草稿接受 · 27.4 tok/s! 编辑27.8!)",
                "12/15 (超BF16锚点 · 代码18.7 / 编辑27.8 tok/s)",
                "16/16 (推理8/8 · 语言8/8)",
                "8/9 (C++ 2/3 · Term 2/2 · UI 4/4)",
                "9/9 (4K-64K 4/4 · Vision 5/5)"
            ],
            "speed": {
                "dec_math": 27.4, "dec_code": 18.7, "dec_zh": 18.8,
                "dec_cool": 27.8, "dec_hot": 27.4,
                "pf_4k": 260.7, "pf_11k": 248.0, "pf_32k": 254.0, "pf_64k": 260.0, "pf_69k_div": 162.0
            },
            "details": extract_items(bal_turbo)
        },
        {
            "id": "balanced_192k_turbo",
            "name": "Balanced192K-Turbo Q5 v15（纯 T=1 满血稳态档 ★）",
            "short": "Balanced Q5 v15 (T=1)",
            "tag": "Q5_0+Q6_K+紧凑0-ULP(T≥2)+GPU先行后置预取 · 192K",
            "color": "#2563EB",
            "fill": "rgba(37,99,235,0.18)",
            "dash": "",
            "isOfficial": False,
            "ctx": "192K + Vision",
            "size": "22.84 GB (8.28G L1)",
            "disk": "23.6 GiB (strata 21G + Q5 2.6G)",
            "vram": 578,
            "mem": {"arena": 8.28, "dense": 1.78, "kv": 1.10, "df2": 0.0, "scratch": 0.11, "free": 0.56},
            "ssd": "96.1% 命中 (112K步 97.4%) · 30.4 MB/步 (-18%)",
            "kl": "0.0207 (vs v12.1 KL=0.00000000)",
            "overall": 90.4,
            "cmd": "~/llm/run-qwen4.sh --192k",
            "scores": [86.67, 86.67, 80.0, 100.0, 88.89, 100.0],
            "counts": [
                "26/30 (v12抽检 9/10=90%)",
                "13/15 (effort=high/32K · 前12题12/12!)",
                "12/15 (超BF16锚点)",
                "16/16 (推理8/8 · 语言8/8)",
                "8/9 (C++ 2/3 · Term 2/2 · UI 4/4)",
                "9/9 (4K-64K 4/4 · Vision 5/5)"
            ],
            "speed": {
                "dec_math": 15.5, "dec_code": 20.8, "dec_zh": 22.9,
                "dec_cool": 22.8, "dec_hot": 15.5,
                "pf_4k": 272.0, "pf_11k": 245.7, "pf_32k": 256.7, "pf_64k": 265.4, "pf_69k_div": 162.9
            },
            "details": extract_items(bal_turbo)
        },
        {
            "id": "balanced_192k_v11",
            "name": "Balanced 192K（strata-v11 旧版对照）",
            "short": "Balanced 192K (v11旧版)",
            "tag": "旧版 Q4_0 + LRU 预填充（已淘汰对照）",
            "color": "#7C3AED",
            "fill": "rgba(124,58,237,0.06)",
            "dash": "3,3",
            "isOfficial": False,
            "ctx": "192K + Vision",
            "size": "22.64 GB (8.1G L1)",
            "disk": "23.4 GiB",
            "vram": 997,
            "mem": {"arena": 8.10, "dense": 1.58, "kv": 1.10, "df2": 0.0, "scratch": 0.09, "free": 0.97},
            "ssd": "96.5% 命中 · 6.9K 预填充 LRU 抖动",
            "kl": "0.0409 (Q4_0)",
            "overall": 84.8,
            "cmd": "旧版对照 (已升级至 strata-v15)",
            "scores": [86.67, 53.33, 80.0, 100.0, 88.89, 100.0],
            "counts": ["26/30", "8/15 (medium/8K截断)", "12/15", "16/16", "8/9", "9/9"],
            "speed": {
                "dec_math": 14.5, "dec_code": 20.6, "dec_zh": 20.0,
                "dec_cool": 20.6, "dec_hot": 14.5,
                "pf_4k": 92.6, "pf_11k": 123.1, "pf_32k": 139.4, "pf_64k": 144.9, "pf_69k_div": 28.0
            },
            "details": extract_items(bal_v11)
        },
        {
            "id": "hybrid192k_v7",
            "name": "Hybrid192K-v7（极速全常驻主力 ★）",
            "short": "Hybrid192K-v7",
            "tag": "本机 8.83 GiB 100% RAM 常驻 · 0 SSD",
            "color": "#059669",
            "fill": "rgba(5,150,105,0.16)",
            "dash": "",
            "isOfficial": False,
            "ctx": "192K + Vision",
            "size": "8.83 GiB (全常驻)",
            "disk": "10.5 GiB",
            "vram": 393,
            "mem": {"arena": 8.83, "dense": 1.42, "kv": 1.10, "df2": 0.0, "scratch": 0.11, "free": 0.38},
            "ssd": "100% 内存常驻 · 0 SSD 读取",
            "kl": "混合压缩专家",
            "overall": 67.8,
            "cmd": "~/llm/run-qwen4.sh",
            "scores": [60.0, 33.33, 66.67, 68.75, 88.89, 88.89],
            "counts": ["18/30 (领先Compact +10%)", "5/15 (前6题5/6)", "10/15 (领先Compact +6.7%)", "11/16 (推理7/8=87.5% · 语言4/8)", "8/9 (追平满血 Balanced!)", "8/9 (64K命中 · Vision 5/5)"],
            "speed": {
                "dec_math": 36.0, "dec_code": 49.0, "dec_zh": 49.0,
                "dec_cool": 49.0, "dec_hot": 36.0,
                "pf_4k": 232.5, "pf_11k": 241.8, "pf_32k": 258.6, "pf_64k": 262.4, "pf_69k_div": 245.0
            },
            "details": extract_items(hyb_v7)
        },
        {
            "id": "compact_256k",
            "name": "Compact 256K（官方 11.5 GB 压缩档）",
            "short": "Compact 256K",
            "tag": "官方 S1.5/E8P 压缩 · 100% RAM 常驻",
            "color": "#D97706",
            "fill": "rgba(217,119,6,0.11)",
            "dash": "8,4",
            "isOfficial": False,
            "ctx": "256K + Vision",
            "size": "11.5 GB (全常驻)",
            "disk": "11.5 GiB",
            "vram": 714,
            "mem": {"arena": 8.05, "dense": 1.52, "kv": 1.46, "df2": 0.0, "scratch": 0.11, "free": 0.70},
            "ssd": "100% 内存常驻 · 0 SSD 读取",
            "kl": "官方激进压缩",
            "overall": 64.5,
            "cmd": "~/llm/run-qwen4.sh --fast",
            "scores": [50.0, 40.0, 60.0, 81.25, 66.67, 88.89],
            "counts": ["15/30", "6/15", "9/15", "13/16 (推理6/8 · 语言7/8)", "6/9 (C++ 0/3 · Term 2/2 · UI 4/4)", "8/9 (64K未命中 · Vision 5/5)"],
            "speed": {
                "dec_math": 36.5, "dec_code": 38.1, "dec_zh": 38.1,
                "dec_cool": 38.1, "dec_hot": 36.5,
                "pf_4k": 187.8, "pf_11k": 201.7, "pf_32k": 201.9, "pf_64k": 209.6, "pf_69k_div": 195.0
            },
            "details": extract_items(comp_256k)
        },
    ]
}

HTML = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Qwen4-35B-A3B 本机 16GB M5 Air (strata-v15 Hyper) vs 官方 BF16 全景分析面板</title>
<style>
  :root {{
    --bg: #F8FAFC; --card: #FFFFFF; --border: #E2E8F0; --text: #0F172A; --muted: #64748B;
    --cyan: #0284C7; --blue: #2563EB; --green: #059669; --amber: #D97706; --red: #DC2626; --purple: #7C3AED;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1460px; margin: 0 auto; }}
  header {{
    background: linear-gradient(135deg, #0F172A 0%, #0C4A6E 52%, #1E3A8A 100%);
    color: #fff; border-radius: 18px; padding: 26px 30px; margin-bottom: 20px;
    box-shadow: 0 10px 28px rgba(15,23,42,0.16);
  }}
  header h1 {{ margin: 0 0 8px; font-size: 24px; font-weight: 700; letter-spacing: -0.01em; }}
  header p {{ margin: 0; color: #CBD5E1; font-size: 13.5px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .badge {{
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 999px; padding: 4px 12px; font-size: 12px; color: #F1F5F9;
  }}
  .badge strong {{ color: #7DD3FC; }}
  .grid-top {{ display: grid; grid-template-columns: 1.12fr 1fr; gap: 20px; margin-bottom: 20px; }}
  @media (max-width: 1080px) {{ .grid-top {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 20px 22px; box-shadow: 0 2px 10px rgba(15,23,42,0.04);
  }}
  .card h2 {{ margin: 0 0 4px; font-size: 17px; font-weight: 700; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }}
  .sub {{ font-size: 12.5px; color: var(--muted); margin: 0 0 14px; }}
  .toggles {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .toggle-btn {{
    display: inline-flex; align-items: center; gap: 7px; padding: 6px 11px; border-radius: 999px;
    border: 1.5px solid var(--border); background: #fff; cursor: pointer; font-size: 12.5px;
    font-weight: 600; color: var(--text); transition: all 0.15s; user-select: none;
  }}
  .toggle-btn.off {{ opacity: 0.42; background: #F1F5F9; text-decoration: line-through; }}
  .swatch {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
  .svg-box {{ position: relative; width: 100%; display: flex; justify-content: center; }}
  svg text {{ user-select: none; }}
  .tooltip {{
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: rgba(15,23,42,0.96); color: #F8FAFC; padding: 11px 14px; border-radius: 10px;
    font-size: 12.5px; max-width: 360px; box-shadow: 0 12px 28px rgba(0,0,0,0.28);
    border: 1px solid rgba(148,163,184,0.25);
  }}
  .tooltip h4 {{ margin: 0 0 6px; font-size: 13px; color: #7DD3FC; }}
  .tooltip .row {{ display: flex; justify-content: space-between; gap: 14px; margin: 3px 0; }}
  .tabs {{ display: inline-flex; background: #F1F5F9; border-radius: 10px; padding: 3px; gap: 3px; flex-wrap: wrap; }}
  .tab {{
    border: none; background: transparent; padding: 5px 10px; border-radius: 7px;
    font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer;
  }}
  .tab.active {{ background: #fff; color: var(--text); box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .right-stack {{ display: flex; flex-direction: column; gap: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.8px; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid #EEF2F7; text-align: center; }}
  th {{ background: #F8FAFC; color: #334155; font-weight: 700; font-size: 12.2px; }}
  td:first-child, th:first-child {{ text-align: left; font-weight: 600; }}
  tr.hl {{ background: #F0F9FF; }}
  tr.hl-green {{ background: #ECFDF5; }}
  tr.hl-amber {{ background: #FFFBEB; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11.8px; }}
  .pill-win {{ background: #DBEAFE; color: #1D4ED8; }}
  .pill-cyan {{ background: #E0F2FE; color: #0369A1; }}
  .pill-fast {{ background: #D1FAE5; color: #047857; }}
  .pill-bf16 {{ background: #FEE2E2; color: #B91C1C; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  @media (max-width: 960px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
    border-top: 4px solid var(--cyan);
  }}
  .kpi.blue {{ border-top-color: var(--blue); }}
  .kpi.green {{ border-top-color: var(--green); }}
  .kpi.red {{ border-top-color: var(--red); }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .kpi .val {{ font-size: 22px; font-weight: 800; margin: 4px 0 2px; }}
  .kpi .note {{ font-size: 11.5px; color: #475569; }}
  .two-col {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 20px; margin-bottom: 20px; }}
  @media (max-width: 1020px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .mem-row {{ margin-bottom: 12px; }}
  .mem-hdr {{ display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 700; margin-bottom: 4px; }}
  .mem-bar {{ display: flex; height: 22px; border-radius: 7px; overflow: hidden; border: 1px solid #CBD5E1; background: #F1F5F9; }}
  .mem-seg {{ display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: 700; color: #fff; white-space: nowrap; overflow: hidden; }}
  .mem-legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: #475569; margin-top: 8px; }}
  .mem-legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .mem-legend i {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
  .opt-list {{ margin: 0; padding-left: 18px; font-size: 12.8px; color: #334155; }}
  .opt-list li {{ margin-bottom: 7px; }}
  .falsified {{ background: #FEF2F2; border: 1px solid #FECACA; border-radius: 10px; padding: 10px 13px; margin-top: 12px; font-size: 12px; color: #7F1D1D; }}
  .matrix-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(46px, 1fr)); gap: 6px; margin-top: 10px; }}
  .q-cell {{
    border-radius: 8px; padding: 6px 4px; text-align: center; font-size: 11.5px; font-weight: 700;
    border: 1px solid #E2E8F0; cursor: default;
  }}
  .q-ok {{ background: #DCFCE7; color: #166534; border-color: #86EFAC; }}
  .q-half {{ background: #FEF9C3; color: #854D0E; border-color: #FDE047; }}
  .q-no {{ background: #FEE2E2; color: #991B1B; border-color: #FCA5A5; }}
  .cmd-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  @media (max-width: 960px) {{ .cmd-grid {{ grid-template-columns: 1fr; }} }}
  .cmd-box {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    background: #0F172A; color: #E2E8F0; padding: 9px 12px; border-radius: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; margin-top: 8px;
  }}
  .copy-btn {{
    background: #334155; color: #fff; border: none; border-radius: 6px; padding: 4px 10px;
    font-size: 11.5px; cursor: pointer; font-weight: 600; flex-shrink: 0;
  }}
  .copy-btn:hover {{ background: #475569; }}
  .foot {{ margin-top: 18px; font-size: 12px; color: var(--muted); text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Qwen4-35B-A3B 本机 16GB M5 Air (strata-v15 Hyper) vs 官方 BF16 · 六维智商 / 速度 / 占用全景面板</h1>
    <p>Apple MacBook Air M5 / 16GB（10 GPU 核 · 153 GB/s · 无风扇 · 零 sudo）｜统一引擎 <strong>strata-v15 Hyper Exact FP32</strong>｜697t 域外留出集门禁（对比不可变 v12.1）<strong>KL = 0.00000000 · Top1 = 100.00% · max_dLP = 0.0000000</strong>（严格零智商损失）</p>
    <div class="badges">
      <span class="badge"><strong>Q5 + DFlash2 v15 Hyper ★</strong>：6维 90.4% · AIME数学 27.4 / 代码编辑 27.8 (+23%!) / 代码 18.7 / 中文 18.8 / 4K PF 260.7 · DF2 273M · 余 531 MiB</span>
      <span class="badge"><strong>Balanced Q5 v15 (T=1)</strong>：6维 90.4% · 冷态 20.8–22.9 / 热态 18.1–22.8 tok/s · 4K预填充 272 tok/s · 命中 96.1% · 余 578 MiB</span>
      <span class="badge"><strong>Hybrid192K-v7</strong>：全常驻 0 SSD · 49.0 tok/s 极速解码 · 工程代理 88.9% 追平满血 · 余 393 MiB</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">★ 当前主力 · Q5 + DFlash2 v15 Hyper</div>
      <div class="val">90.4% · 27.4–27.8 tok/s</div>
      <div class="note">KL=0.00000000 零损投机 · AIME 27.4 (+77% vs热T1) / 编辑 27.8 (+23% vs v14) · 余 531 MiB (-44% swap)</div>
    </div>
    <div class="kpi blue">
      <div class="lbl">满血稳态 · Balanced Q5 v15 (T=1)</div>
      <div class="val">90.4% · 272 tok/s PF</div>
      <div class="note">AIME25 86.7% (13/15) · 冷态 20.8–22.9 / 热态 18.1–22.8 tok/s · 命中 96.1% · 余 578 MiB</div>
    </div>
    <div class="kpi green">
      <div class="lbl">极速常驻 · Hybrid192K-v7 (0 SSD)</div>
      <div class="val">67.8% · 49.0 tok/s</div>
      <div class="note">8.83 GiB 全常驻零 SSD 磨损 · 工程代理 88.9% 追平满血 · 64K 捞针 &amp; Vision 5/5 · 余 393 MiB</div>
    </div>
    <div class="kpi red">
      <div class="lbl">官方 BF16 官模锚点（云端 70 GB）</div>
      <div class="val">86.9% / 93.3%</div>
      <div class="note">GPQA 86.9% · AIME25 ~93.3% · LCB 76.3%（本机 Q5 v15 已在 GPQA 追平、LCB 反超、AIME 仅差 1 题）</div>
    </div>
  </div>

  <div class="grid-top">
    <div class="card">
      <h2>
        <span>六维能力雷达图（含官方 BF16 锚点对比）</span>
        <span style="font-size:12px;font-weight:500;color:#64748B;">点击图例开关曲线 · 悬停查看明细</span>
      </h2>
      <p class="sub"><strong>Q5 + DFlash2 v15 Hyper</strong> 与 <strong>Balanced Q5 v15</strong> 经严格验证 <code>KL=0.00000000</code>、六维智商 100% 重合（默认叠开其一以保持清晰，可随时点击图例切换）；红钻虚线为官方 BF16 公布锚点。</p>
      <div class="toggles" id="radar-toggles"></div>
      <div class="svg-box"><svg id="radar-svg" viewBox="0 0 680 540" width="100%" style="max-width:680px;"></svg></div>
    </div>

    <div class="right-stack">
      <div class="card">
        <h2>
          <span>Token 速度实测对比（解码 &amp; 预填充）</span>
          <div class="tabs" id="speed-tabs">
            <button class="tab active" data-mode="workloads">数学/代码/中文解码</button>
            <button class="tab" data-mode="prefill">4K–64K 预填充</button>
            <button class="tab" data-mode="decode">冷/热态综合</button>
            <button class="tab" data-mode="stress">6.9K 非重复压测</button>
          </div>
        </h2>
        <p class="sub" id="speed-sub"></p>
        <div class="svg-box"><svg id="bar-svg" viewBox="0 0 580 255" width="100%"></svg></div>
      </div>

      <div class="card">
        <h2>
          <span>帕累托前沿：6 维智商 vs 吞吐速度（气泡 = 空闲显存）</span>
          <div class="tabs" id="pareto-tabs">
            <button class="tab active" data-x="dec_math">横轴: AIME 数学解码</button>
            <button class="tab" data-x="dec_cool">横轴: 冷态综合解码</button>
            <button class="tab" data-x="pf_64k">横轴: 64K 预填充</button>
          </div>
        </h2>
        <p class="sub">右上角为绝对优势区：<strong>DFlash2 v15 Hyper</strong> 在零智商损失下把满血 <code>90.4%</code> 曲线向右狂推至 <strong>27.4–27.8 tok/s</strong>！</p>
        <div class="svg-box"><svg id="pareto-svg" viewBox="0 0 580 235" width="100%"></svg></div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <h2>全维度同题对比总表（六维智商 · Token 速度 · 显存/内存/磁盘占用）</h2>
    <p class="sub">全部本机数据实测于 16GB M5 Air（关闭 Lark/Safari 清内存，严格锁定 192K+Vision、零 sudo）。<code>Balanced Q5 v15</code> 与 <code>Q5 + DFlash2 v15 Hyper</code> 经 697t 域外留出集与实机 5 组贪心验证 <strong>KL = 0.00000000 / code=True edit=True zh=True math=True</strong>。</p>
    <div style="overflow-x:auto;">
      <table id="summary-table"></table>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <h2>16GB 统一内存 Metal 显存占用剖面（Metal 上限 11.84 GiB · 安全红线 ≥ 512 MiB）</h2>
      <p class="sub">说明：<code>Balanced-rot-q5_0.gguf</code> 的 <code>1.02 GB</code> BF16 词嵌入保持在文件映射 CPU 端不占显存；Vision <code>mmproj</code> 运行于 CPU 端；空闲态 macOS 自动解绑 Metal 内存（实测空闲 wired 仅 <code>2.21 GiB</code>，系统可用率 <code>36%</code>）。</p>
      <div id="mem-bars"></div>
      <div class="mem-legend">
        <span><i style="background:#2563EB"></i>GPU L1 专家池 (Arena)</span>
        <span><i style="background:#7C3AED"></i>稠密权重 W_ (Q5_0+Q6_K)</span>
        <span><i style="background:#0891B2"></i>192K/256K int4 KV</span>
        <span><i style="background:#F59E0B"></i>DFlash2 v15 (273 MiB)</span>
        <span><i style="background:#64748B"></i>运行时缓冲</span>
        <span><i style="background:#10B981"></i>启动空闲安全显存</span>
      </div>
    </div>

    <div class="card">
      <h2>strata-v15 Hyper 零智商损失提速拆解与科学证伪</h2>
      <p class="sub">严格门禁（vs 不可变 v12.1）：<strong>697t 域外 KL = 0.00000000 · Top1 = 100.00% · max_dLP = 0.0000000</strong></p>
      <ul class="opt-list">
        <li><strong>紧凑寄存器 0-ULP <code>gemv_q6k_c</code> + <code>gemv_q5_0_c</code>（<code>T≥2</code>）</strong>：用 <code>ushort[8]/char4[8]</code>（8 寄存器）替代 <code>float[32]+xs[32]</code>（74–116 寄存器）并扩 TG 至 <code>S=8/16</code>，同频零漂移 <code>KPROF_T6</code> 实测 <strong><code>output.weight Q6_K -21.2%</code>（<code>7.80→6.15 ms</code>）、<code>Q5_0</code> 稠密 <code>-12.3%~-14.5%</code>、整窗 GPU <code>-6.7%</code></strong>！</li>
        <li><strong>GPU 先行唤醒后置预取（<code>POST_PRE=1</code>）+ 零分配 <code>at_layer</code> + 无竞态复用 <code>ev_sem</code> + <code>O(1)</code> 空槽复用</strong>：每层先唤醒 GPU 执行 MoE 再由 CPU 异步调度 <code>l+1</code> 预取，消除每步 80+ 次堆分配与 40 次信号量创建。</li>
        <li><strong>无损显存回收 <code>STRATA_DF2_LOG_MIB=0</code></strong>（叠加 v14 Q4_0 40K头+FP16 KV+逐Token预取）：DFlash2 再瘦身至 <strong><code>273 MiB</code>（累计 <code>-76 MiB</code>）</strong>，空闲显存反增至 <strong><code>531 MiB (+8 MiB)</code></strong>，<code>dSwapouts</code> 直降 <strong><code>-44.1%</code></strong>；实机 <strong>代码编辑 27.8 (+23%) / AIME 27.4 / 中文 18.8 / 代码 18.7 / 4K PF 260.7 tok/s</strong>！</li>
      </ul>
      <div class="falsified">
        <strong>本轮实测证伪（已坚决剔除，绝不虚报）：</strong><br/>
        • <strong>v15 证伪项</strong>：<strong>2-Segment SLRU</strong>（跨领域锁定旧热点致缺页增 <code>+3.2~+7.2/步</code>）、<strong><code>--lookup-chain 2</code></strong>（编辑推高至 T=8 反降速）、<strong><code>DF2 KV_Q8</code></strong>（仅省 5M 却微降代码接受率）、<strong>单-TG 分组 <code>bal5_g2</code></strong>（0-ULP 仍因 N=4 寄存器膨胀+长尾不均慢于 M5 L2 原核）、<strong><code>EARLY_PRE</code></strong>（争抢 NVMe 且破一致性）、<strong><code>half4</code> 缓存 GEMV</strong>（16 regs 慢 1.1ms）均已彻底剔除。<br/>
        • <strong>v14 物理铁律延续</strong>：<code>F_NOCACHE=1</code> + 禁用 Tier-2 CPU RAM + 保留 <code>≥520 MiB</code> 呼吸空间，避免 16GB macOS 剧烈交换。
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <h2>
      <span>逐题正误分布钻取（本地实测 94 项）</span>
      <div class="tabs" id="drill-tabs">
        <button class="tab active" data-ax="gpqa_diamond">GPQA (30题)</button>
        <button class="tab" data-ax="aime25">AIME25-I (15题)</button>
        <button class="tab" data-ax="livecodebench">LiveCodeBench (15题)</button>
        <button class="tab" data-ax="livebench_rl">LiveBench R+L (16题)</button>
      </div>
    </h2>
    <p class="sub">绿色 = 满分通过，黄色 = 部分得分，红色 = 未通过 / 超时。直观看到满血 Balanced Q5 v15（含 DFlash2 零损等价版）为何在科学/数学/编程/语言上断层领先。</p>
    <div id="drill-body"></div>
  </div>

  <div class="card">
    <h2>三档一键切换命令（DeepSeek Harness &amp; ChatGPT / Codex 零修改直连）</h2>
    <p class="sub">全档位共享统一 OpenAI 端口 <code>http://127.0.0.1:8080/v1</code> 与模型名 <code>qwen4-35b-a3b-balanced</code>，随时 8–10 秒秒切：</p>
    <div class="cmd-grid">
      <div>
        <div style="font-size:13px;font-weight:700;color:#0369A1;">🚀 主力零损加速 · Q5 + DFlash2 v15 Hyper（当前运行中 ★）</div>
        <div style="font-size:12px;color:#64748B;">深度推理/数学/重构 · 6维 90.4% · AIME 27.4 / 编辑 27.8 / 代码 18.7 / 中文 18.8 · KL=0 · 余 531 MiB</div>
        <div class="cmd-box"><span>~/llm/run-qwen4.sh --192k-df2</span><button class="copy-btn" onclick="copyCmd(this,'~/llm/run-qwen4.sh --192k-df2')">复制</button></div>
      </div>
      <div>
        <div style="font-size:13px;font-weight:700;color:#1D4ED8;">🧠 满血纯 T=1 稳态 · Balanced Q5 v15</div>
        <div style="font-size:12px;color:#64748B;">长文档高预填充 265–272 tok/s · 冷态 20.8–22.9 / 热态 18.1–22.8 tok/s · 余 578 MiB</div>
        <div class="cmd-box"><span>~/llm/run-qwen4.sh --192k</span><button class="copy-btn" onclick="copyCmd(this,'~/llm/run-qwen4.sh --192k')">复制</button></div>
      </div>
      <div>
        <div style="font-size:13px;font-weight:700;color:#047857;">⚡ 极速全常驻 · Hybrid192K-v7（0 SSD）</div>
        <div style="font-size:12px;color:#64748B;">日常高频对话/工程代理 88.9% 追平满血 · 49.0 tok/s 极速 · 余 393 MiB</div>
        <div class="cmd-box"><span>~/llm/run-qwen4.sh</span><button class="copy-btn" onclick="copyCmd(this,'~/llm/run-qwen4.sh')">复制</button></div>
      </div>
    </div>
  </div>

  <div class="foot">更新时间：2026-12-10（strata-v15 Hyper 实机验收版）· 不可变快照：snapshots/balanced192k-turbo-v15-hyper (SHA-256 全量校验通过) · 100% 本地离线可浏览</div>
</div>
<div class="tooltip" id="tip"></div>

<script>
const DATA = {json.dumps(PAYLOAD, ensure_ascii=False)};
const activeModels = new Set(["official_bf16", "balanced_192k_turbo", "hybrid192k_v7", "compact_256k"]);
const tip = document.getElementById("tip");

function showTip(e, html) {{
  tip.innerHTML = html;
  tip.style.display = "block";
  const pad = 14;
  let x = e.clientX + pad, y = e.clientY + pad;
  if (x + 360 > window.innerWidth) x = e.clientX - 360 - pad;
  if (y + 240 > window.innerHeight) y = e.clientY - 200;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}}
function hideTip() {{ tip.style.display = "none"; }}
function copyCmd(btn, txt) {{
  navigator.clipboard?.writeText(txt);
  const old = btn.textContent; btn.textContent = "已复制";
  setTimeout(() => btn.textContent = old, 1200);
}}

// ---- 1. TOGGLES ----
const togBox = document.getElementById("radar-toggles");
DATA.models.forEach(m => {{
  const b = document.createElement("button");
  b.className = "toggle-btn" + (activeModels.has(m.id) ? "" : " off");
  b.innerHTML = `<span class="swatch" style="background:${{m.color}}"></span>${{m.short}}`;
  b.onclick = () => {{
    if (activeModels.has(m.id)) activeModels.delete(m.id); else activeModels.add(m.id);
    b.classList.toggle("off", !activeModels.has(m.id));
    renderRadar();
  }};
  togBox.appendChild(b);
}});

// ---- 2. SVG RADAR ----
function renderRadar() {{
  const svg = document.getElementById("radar-svg");
  const cx = 340, cy = 272, R = 195, N = DATA.axes.length;
  const pt = (i, val) => {{
    const a = -Math.PI/2 + (2*Math.PI*i)/N;
    const r = (val/100)*R;
    return [cx + r*Math.cos(a), cy + r*Math.sin(a)];
  }};
  let out = "";
  [20,40,60,80,100].forEach(lv => {{
    const pts = Array.from({{length:N}}, (_,i)=>pt(i,lv).join(",")).join(" ");
    out += `<polygon points="${{pts}}" fill="${{lv===100?'#F8FAFC':'none'}}" stroke="#CBD5E1" stroke-dasharray="${{lv===100?'':'4,3'}}" stroke-width="${{lv===100?1.3:0.9}}"/>`;
    out += `<text x="${{cx+5}}" y="${{cy-(lv/100)*R+4}}" font-size="10.5" fill="#94A3B8">${{lv}}%</text>`;
  }});
  DATA.axes.forEach((ax, i) => {{
    const [x2, y2] = pt(i, 100);
    out += `<line x1="${{cx}}" y1="${{cy}}" x2="${{x2}}" y2="${{y2}}" stroke="#CBD5E1" stroke-width="1"/>`;
    const [lx, ly] = pt(i, 118);
    const anc = Math.abs(lx - cx) < 12 ? "middle" : (lx > cx ? "start" : "end");
    const dx = anc === "start" ? -12 : (anc === "end" ? 12 : 0);
    out += `<text x="${{lx+dx}}" y="${{ly-4}}" text-anchor="${{anc}}" font-size="12.5" font-weight="700" fill="#0F172A">${{ax.short}}</text>`;
    out += `<text x="${{lx+dx}}" y="${{ly+12}}" text-anchor="${{anc}}" font-size="11" fill="#64748B">${{ax.zh}}</text>`;
  }});
  const order = ["compact_256k","balanced_192k_v11","hybrid192k_v7","balanced_192k_turbo","balanced_192k_df2","official_bf16"];
  order.forEach(id => {{
    if (!activeModels.has(id)) return;
    const m = DATA.models.find(x => x.id === id);
    if (m.isOfficial) {{
      const valid = [0,1,2].map(i => pt(i, m.scores[i]));
      out += `<polyline points="${{valid.map(p=>p.join(',')).join(' ')}}" fill="none" stroke="${{m.color}}" stroke-width="2.4" stroke-dasharray="${{m.dash}}"/>`;
      [0,1,2].forEach(i => {{
        const [x,y] = pt(i, m.scores[i]);
        out += `<polygon points="${{x}},${{y-7}} ${{x+7}},${{y}} ${{x}},${{y+7}} ${{x-7}},${{y}}" fill="${{m.color}}" stroke="#fff" stroke-width="1.5" data-mid="${{m.id}}" data-ax="${{i}}" class="vtx"/>`;
        const oy = i===0 ? -13 : (i===1 ? -11 : 16);
        const ox = i===2 ? 22 : (i===1 ? 26 : 0);
        out += `<rect x="${{x+ox-32}}" y="${{y+oy-10}}" width="64" height="16" rx="4" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="0.9"/>`;
        out += `<text x="${{x+ox}}" y="${{y+oy+2}}" text-anchor="middle" font-size="10" font-weight="700" fill="#B91C1C">BF16 ${{m.scores[i]}}%</text>`;
      }});
    }} else {{
      const pts = m.scores.map((v,i)=>pt(i,v).join(",")).join(" ");
      const isMain = id === "balanced_192k_turbo" || id === "balanced_192k_df2";
      out += `<polygon points="${{pts}}" fill="${{m.fill}}" stroke="${{m.color}}" stroke-width="${{isMain?2.8:2.1}}" stroke-dasharray="${{m.dash}}"/>`;
      m.scores.forEach((v,i) => {{
        const [x,y] = pt(i,v);
        out += `<circle cx="${{x}}" cy="${{y}}" r="${{isMain?5.2:4.2}}" fill="${{m.color}}" stroke="#fff" stroke-width="1.5" data-mid="${{m.id}}" data-ax="${{i}}" class="vtx" style="cursor:pointer;"/>`;
      }});
    }}
  }});
  DATA.axes.forEach((ax, i) => {{
    const [x,y] = pt(i, 62);
    out += `<circle cx="${{x}}" cy="${{y}}" r="28" fill="transparent" class="ax-zone" data-ax="${{i}}" style="cursor:pointer;"/>`;
  }});
  svg.innerHTML = out;

  svg.querySelectorAll(".vtx, .ax-zone").forEach(el => {{
    el.addEventListener("mousemove", e => {{
      const i = +el.dataset.ax;
      const ax = DATA.axes[i];
      let html = `<h4>${{ax.short}} · ${{ax.zh}}</h4><div style="color:#94A3B8;font-size:11px;margin-bottom:6px;">${{ax.bf16_note}}</div>`;
      DATA.models.forEach(m => {{
        if (!activeModels.has(m.id)) return;
        const sc = m.scores[i];
        const val = sc === null ? "—" : `${{sc.toFixed(1)}}%`;
        const cnt = m.counts[i];
        html += `<div class="row"><span><span class="swatch" style="background:${{m.color}};vertical-align:middle;margin-right:6px;"></span>${{m.short}}</span><strong>${{val}}</strong></div>`;
        if (cnt && sc !== null) html += `<div style="color:#CBD5E1;font-size:11px;margin:-2px 0 4px 17px;">${{cnt}}</div>`;
      }});
      showTip(e, html);
    }});
    el.addEventListener("mouseleave", hideTip);
  }});
}}

// ---- 3. SPEED BAR CHART ----
let speedMode = "workloads";
document.querySelectorAll("#speed-tabs .tab").forEach(t => {{
  t.onclick = () => {{
    document.querySelectorAll("#speed-tabs .tab").forEach(x=>x.classList.remove("active"));
    t.classList.add("active"); speedMode = t.dataset.mode; renderBars();
  }};
}});
function renderBars() {{
  const svg = document.getElementById("bar-svg");
  const sub = document.getElementById("speed-sub");
  const locals = DATA.models.filter(m => !m.isOfficial);
  let groups = [], maxY = 58;
  if (speedMode === "workloads") {{
    sub.innerHTML = "满血 AIME 数学长链 (643t) / 代码 C++20 (220t) / 中文长文 (220t) 实测：<strong>Q5 + DFlash2 v15</strong> 数学飙升至 <strong>27.4 tok/s (+77% vs热T1)</strong>、代码编辑 <strong>27.8 tok/s (+23% vs v14)</strong>！";
    groups = [
      {{lbl:"AIME 数学长链(热)", key:"dec_math"}},
      {{lbl:"代码 C++20", key:"dec_code"}},
      {{lbl:"中文长文", key:"dec_zh"}}
    ];
    maxY = 56;
  }} else if (speedMode === "prefill") {{
    sub.innerHTML = "官方同题 4K / 11K / 32K / 64K 预填充吞吐 (tok/s)：<strong>Balanced Q5 v15</strong> 4K 达 <strong>272 tok/s</strong>、<strong>DFlash2 v15</strong> 4K 实测 <strong>260.7 tok/s</strong>！";
    groups = [
      {{lbl:"4K Prefill", key:"pf_4k"}}, {{lbl:"11K Prefill", key:"pf_11k"}},
      {{lbl:"32K Prefill", key:"pf_32k"}}, {{lbl:"64K Prefill", key:"pf_64k"}}
    ];
    maxY = 300;
  }} else if (speedMode === "decode") {{
    sub.innerHTML = "冷态/代码编辑解码 vs 连续热态长链解码 (tok/s)：DFlash2 v15 在热态长烤与重构编辑中优势最大（<strong>27.4–27.8 vs 15.5–16.9 tok/s</strong>）！";
    groups = [
      {{lbl:"冷态 / 主力峰值解码", key:"dec_cool"}}, {{lbl:"热态长链持续解码", key:"dec_hot"}}
    ];
    maxY = 56;
  }} else {{
    sub.innerHTML = "非重复多领域 6.9K 压测 (tok/s)：旧版 v11 触发 Belady LRU 抖动超时 (&lt;28)，v15 MRU+CHUNK=512 稳居 <strong>162–163 tok/s</strong>！";
    groups = [{{lbl:"非重复多领域 6.9K 真实预填充吞吐", key:"pf_69k_div"}}];
    maxY = 280;
  }}
  const W = 580, H = 255, ml = 42, mr = 14, mt = 34, mb = 34;
  const pw = W - ml - mr, ph = H - mt - mb;
  let out = "";
  for (let g=0; g<=4; g++) {{
    const y = mt + ph - (g/4)*ph;
    const v = Math.round((g/4)*maxY);
    out += `<line x1="${{ml}}" y1="${{y}}" x2="${{W-mr}}" y2="${{y}}" stroke="#E2E8F0" stroke-dasharray="3,3"/>`;
    out += `<text x="${{ml-6}}" y="${{y+4}}" text-anchor="end" font-size="10.5" fill="#64748B">${{v}}</text>`;
  }}
  const gw = pw / groups.length;
  const bw = Math.min(28, (gw - 22) / locals.length);
  groups.forEach((gr, gi) => {{
    const gx = ml + gi*gw + gw/2;
    out += `<text x="${{gx}}" y="${{H-10}}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#334155">${{gr.lbl}}</text>`;
    const startX = gx - (locals.length*bw + (locals.length-1)*3)/2;
    locals.forEach((m, mi) => {{
      const val = m.speed[gr.key] || 0;
      const bh = (val/maxY)*ph;
      const x = startX + mi*(bw+3), y = mt + ph - bh;
      const lblTxt = (m.id==="balanced_192k_v11" && gr.key==="pf_69k_div") ? "<28" : (val < 60 ? val.toFixed(1) : Math.round(val));
      out += `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{bh}}" rx="4" fill="${{m.color}}" opacity="${{m.id==='balanced_192k_v11'?0.45:0.92}}" class="bbar" data-mid="${{m.id}}" data-val="${{val}}" data-gr="${{gr.lbl}}" style="cursor:pointer;"/>`;
      out += `<text x="${{x+bw/2}}" y="${{y-4}}" text-anchor="middle" font-size="9.2" font-weight="700" fill="${{m.color}}">${{lblTxt}}</text>`;
    }});
  }});
  // Two-row compact legend at top
  let lx = ml, ly = 11;
  locals.forEach((m, idx) => {{
    if (idx === 3) {{ lx = ml; ly = 24; }}
    out += `<rect x="${{lx}}" y="${{ly-8}}" width="9" height="9" rx="2" fill="${{m.color}}" opacity="${{m.id==='balanced_192k_v11'?0.5:0.95}}"/>`;
    out += `<text x="${{lx+12}}" y="${{ly}}" font-size="10" font-weight="600" fill="#334155">${{m.short}}</text>`;
    lx += m.short.length * 6.5 + 32;
  }});
  svg.innerHTML = out;
  svg.querySelectorAll(".bbar").forEach(el => {{
    el.addEventListener("mousemove", e => {{
      const m = DATA.models.find(x=>x.id===el.dataset.mid);
      showTip(e, `<h4>${{m.name}}</h4><div class="row"><span>${{el.dataset.gr}}</span><strong>${{el.dataset.val}} tok/s</strong></div><div class="row"><span>启动空闲显存</span><strong>${{m.vram}} MiB</strong></div><div class="row"><span>SSD / 命中</span><strong>${{m.ssd}}</strong></div>`);
    }});
    el.addEventListener("mouseleave", hideTip);
  }});
}}

// ---- 4. PARETO SCATTER ----
let paretoX = "dec_math";
document.querySelectorAll("#pareto-tabs .tab").forEach(t => {{
  t.onclick = () => {{
    document.querySelectorAll("#pareto-tabs .tab").forEach(x=>x.classList.remove("active"));
    t.classList.add("active"); paretoX = t.dataset.x; renderPareto();
  }};
}});
function renderPareto() {{
  const svg = document.getElementById("pareto-svg");
  const W = 580, H = 235, ml = 48, mr = 24, mt = 18, mb = 36;
  const pw = W - ml - mr, ph = H - mt - mb;
  const minX = paretoX==="pf_64k" ? 120 : (paretoX==="dec_math" ? 10 : 15);
  const maxX = paretoX==="pf_64k" ? 285 : (paretoX==="dec_math" ? 44 : 55);
  const minY = 58, maxY = 95;
  const sx = v => ml + ((v-minX)/(maxX-minX))*pw;
  const sy = v => mt + ph - ((v-minY)/(maxY-minY))*ph;
  let out = `<rect x="${{ml}}" y="${{mt}}" width="${{pw}}" height="${{ph}}" fill="#FAFCFF" stroke="#E2E8F0"/>`;
  [60,70,80,90].forEach(yv => {{
    const y = sy(yv);
    out += `<line x1="${{ml}}" y1="${{y}}" x2="${{W-mr}}" y2="${{y}}" stroke="#E2E8F0" stroke-dasharray="3,3"/>`;
    out += `<text x="${{ml-6}}" y="${{y+4}}" text-anchor="end" font-size="10.5" fill="#64748B">${{yv}}%</text>`;
  }});
  const xticks = paretoX==="pf_64k" ? [140,180,220,260] : (paretoX==="dec_math" ? [15,20,25,30,35,40] : [20,30,40,50]);
  xticks.forEach(xv => {{
    const x = sx(xv);
    out += `<line x1="${{x}}" y1="${{mt}}" x2="${{x}}" y2="${{H-mb}}" stroke="#E2E8F0" stroke-dasharray="3,3"/>`;
    out += `<text x="${{x}}" y="${{H-mb+15}}" text-anchor="middle" font-size="10.5" fill="#64748B">${{xv}}</text>`;
  }});
  const xLbl = paretoX==="pf_64k" ? "64K 长文预填充速度 (tok/s)" : (paretoX==="dec_math" ? "AIME 数学长链热态解码速度 (tok/s)" : "冷态 / 峰值流式解码速度 (tok/s)");
  out += `<text x="${{ml+pw/2}}" y="${{H-4}}" text-anchor="middle" font-size="11" font-weight="700" fill="#475569">${{xLbl}}</text>`;

  const mOld = DATA.models.find(m=>m.id==="balanced_192k_v11");
  const mT1  = DATA.models.find(m=>m.id==="balanced_192k_turbo");
  const mDf2 = DATA.models.find(m=>m.id==="balanced_192k_df2");
  const mHyb = DATA.models.find(m=>m.id==="hybrid192k_v7");
  out += `<defs>
    <marker id="arrB" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563EB"/></marker>
    <marker id="arrC" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0284C7"/></marker>
  </defs>`;
  // Upgrade trajectory: v11 -> Q5 v14 -> DFlash2 v14 Hyper
  out += `<line x1="${{sx(mOld.speed[paretoX])}}" y1="${{sy(mOld.overall)}}" x2="${{sx(mT1.speed[paretoX])-12}}" y2="${{sy(mT1.overall)+2}}" stroke="#2563EB" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arrB)"/>`;
  if (paretoX !== "pf_64k") {{
    out += `<line x1="${{sx(mT1.speed[paretoX])+12}}" y1="${{sy(mT1.overall)}}" x2="${{sx(mDf2.speed[paretoX])-14}}" y2="${{sy(mDf2.overall)}}" stroke="#0284C7" stroke-width="2.2" marker-end="url(#arrC)"/>`;
  }}
  // Pareto frontier curve
  const lead = paretoX === "pf_64k" ? mT1 : mDf2;
  out += `<line x1="${{sx(lead.speed[paretoX])}}" y1="${{sy(lead.overall)}}" x2="${{sx(mHyb.speed[paretoX])}}" y2="${{sy(mHyb.overall)}}" stroke="#0F172A" stroke-width="1.4" stroke-dasharray="2,3" opacity="0.35"/>`;

  DATA.models.filter(m=>!m.isOfficial).forEach(m => {{
    const x = sx(m.speed[paretoX]), y = sy(m.overall);
    const r = 8 + (m.vram/1000)*9.5;
    out += `<circle cx="${{x}}" cy="${{y}}" r="${{r}}" fill="${{m.color}}" opacity="${{m.id==='balanced_192k_v11'?0.35:0.86}}" stroke="#fff" stroke-width="2" class="pdot" data-mid="${{m.id}}" style="cursor:pointer;"/>`;
    let dx = 0, dy = -r - 5;
    if (m.id === "balanced_192k_v11") {{ dy = 22; dx = 6; }}
    else if (m.id === "compact_256k") {{ dy = 22; }}
    else if (m.id === "balanced_192k_turbo") {{ dy = paretoX==="pf_64k" ? -r-6 : 22; dx = paretoX==="pf_64k" ? 0 : -12; }}
    else if (m.id === "balanced_192k_df2") {{ dy = paretoX==="pf_64k" ? 22 : -r-6; dx = paretoX==="pf_64k" ? -28 : 16; }}
    else if (m.id === "hybrid192k_v7") {{ dx = -16; dy = -r-6; }}
    out += `<text x="${{x+dx}}" y="${{y+dy}}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${{m.color}}">${{m.short}}</text>`;
  }});
  svg.innerHTML = out;
  svg.querySelectorAll(".pdot").forEach(el => {{
    el.addEventListener("mousemove", e => {{
      const m = DATA.models.find(x=>x.id===el.dataset.mid);
      showTip(e, `<h4>${{m.name}}</h4>
        <div class="row"><span>6 维综合均分</span><strong>${{m.overall}}%</strong></div>
        <div class="row"><span>AIME 数学解码(热)</span><strong>${{m.speed.dec_math}} tok/s</strong></div>
        <div class="row"><span>代码 / 中文解码</span><strong>${{m.speed.dec_code}} / ${{m.speed.dec_zh}} tok/s</strong></div>
        <div class="row"><span>4K / 64K 预填充</span><strong>${{m.speed.pf_4k}} / ${{m.speed.pf_64k}} tok/s</strong></div>
        <div class="row"><span>启动空闲显存</span><strong>${{m.vram}} MiB</strong></div>`);
    }});
    el.addEventListener("mouseleave", hideTip);
  }});
}}

// ---- 5. SUMMARY TABLE ----
function renderTable() {{
  const tbl = document.getElementById("summary-table");
  const cols = DATA.models;
  let h = `<thead><tr><th>评估维度 / 指标</th>` + cols.map(m => `<th style="color:${{m.color}}">${{m.short}}<div style="font-weight:500;font-size:10.5px;color:#64748B;">${{m.size}}</div></th>`).join("") + `</tr></thead><tbody>`;
  DATA.axes.forEach((ax, i) => {{
    h += `<tr><td>${{ax.short}} <span style="color:#64748B;font-weight:400;font-size:11.5px;">${{ax.zh}}</span></td>`;
    cols.forEach(m => {{
      const sc = m.scores[i];
      if (sc === null) {{ h += `<td style="color:#94A3B8;">—</td>`; return; }}
      const cls = m.isOfficial ? "pill pill-bf16" : (m.id==="balanced_192k_df2" ? "pill pill-cyan" : (sc >= 85 ? "pill pill-win" : ""));
      h += `<td><span class="${{cls}}">${{sc.toFixed(1)}}%</span><div style="font-size:10.5px;color:#64748B;margin-top:2px;">${{m.counts[i]}}</div></td>`;
    }});
    h += `</tr>`;
  }});
  const extra = [
    ["★ 6 维综合总均分", m => m.overall ? `<strong style="font-size:14px;color:${{m.color}}">${{m.overall.toFixed(1)}}%</strong>` : "—", "hl"],
    ["AIME 数学长链解码 (热态)", m => m.speed.dec_math ? `<span class="${{m.id==='balanced_192k_df2'?'pill pill-cyan':(m.id==='hybrid192k_v7'?'pill pill-fast':'')}}">${{m.speed.dec_math}} tok/s</span>` : "云端 API", "hl"],
    ["代码 / 中文流式解码", m => m.speed.dec_code ? `${{m.speed.dec_code}} / ${{m.speed.dec_zh}} tok/s` : "—", ""],
    ["4K / 11K / 32K / 64K 预填充", m => m.speed.pf_64k ? `${{Math.round(m.speed.pf_4k)}} / ${{Math.round(m.speed.pf_11k)}} / ${{Math.round(m.speed.pf_32k)}} / <strong>${{Math.round(m.speed.pf_64k)}}</strong>` : "—", "hl-green"],
    ["专家命中率 / SSD 读盘", m => `<span style="font-size:11.5px;">${{m.ssd}}</span>`, ""],
    ["启动空闲安全显存 (红线≥512M)", m => m.vram ? `<strong style="color:${{m.vram>=512?'#047857':'#B45309'}}">${{m.vram}} MiB</strong> <span style="font-size:11px;color:#64748B;">(${{m.ctx}})</span>` : "需 ~70 GB", "hl-amber"],
    ["磁盘权重占用", m => `<span style="font-size:11.5px;color:#475569;">${{m.disk}}</span>`, ""],
  ];
  extra.forEach(([lbl, fn, rcls]) => {{
    h += `<tr class="${{rcls}}"><td>${{lbl}}</td>` + cols.map(m => `<td>${{fn(m)}}</td>`).join("") + `</tr>`;
  }});
  h += `</tbody>`;
  tbl.innerHTML = h;
}}

// ---- 6. MEMORY / VRAM BREAKDOWN BARS ----
function renderMem() {{
  const box = document.getElementById("mem-bars");
  const totalBudget = 11.84;
  const segDefs = [
    ["arena", "#2563EB", "L1 专家池"],
    ["dense", "#7C3AED", "稠密 W_"],
    ["kv", "#0891B2", "KV 缓存"],
    ["df2", "#F59E0B", "DF2"],
    ["scratch", "#64748B", "缓冲"],
    ["free", "#10B981", "空闲"],
  ];
  let html = "";
  DATA.models.filter(m => m.mem).forEach(m => {{
    const used = (m.mem.arena + m.mem.dense + m.mem.kv + m.mem.df2 + m.mem.scratch).toFixed(2);
    const okTxt = m.vram >= 512 ? `✅ 余 ${{m.vram}} MiB` : `⚠️ 余 ${{m.vram}} MiB`;
    html += `<div class="mem-row"><div class="mem-hdr"><span style="color:${{m.color}}">${{m.short}}</span><span style="color:#475569;font-weight:600;">GPU 活跃 ${{used}} GiB / 11.84 GiB · <strong style="color:${{m.vram>=512?'#047857':'#B45309'}}">${{okTxt}}</strong></span></div><div class="mem-bar">`;
    segDefs.forEach(([k, col, name]) => {{
      const v = m.mem[k];
      if (!v || v <= 0.01) return;
      const pct = (v / totalBudget) * 100;
      const lbl = pct >= 9 ? `${{v.toFixed(2)}}G` : (pct >= 4.2 ? `${{Math.round(v*1024)}}M` : "");
      html += `<div class="mem-seg" style="width:${{pct.toFixed(2)}}%;background:${{col}};" title="${{name}}: ${{v.toFixed(2)}} GiB (${{Math.round(v*1024)}} MiB)">${{lbl}}</div>`;
    }});
    html += `</div></div>`;
  }});
  box.innerHTML = html;
}}

// ---- 7. PER-QUESTION DRILLDOWN ----
let drillAx = "gpqa_diamond";
document.querySelectorAll("#drill-tabs .tab").forEach(t => {{
  t.onclick = () => {{
    document.querySelectorAll("#drill-tabs .tab").forEach(x=>x.classList.remove("active"));
    t.classList.add("active"); drillAx = t.dataset.ax; renderDrill();
  }};
}});
function renderDrill() {{
  const box = document.getElementById("drill-body");
  const showIds = ["balanced_192k_turbo", "hybrid192k_v7", "compact_256k"];
  let html = "";
  showIds.forEach(id => {{
    const m = DATA.models.find(x=>x.id===id);
    const items = m.details[drillAx] || [];
    const ok = items.reduce((a,b)=>a+(b.s||0), 0);
    const label = id === "balanced_192k_turbo" ? "Balanced192K-Turbo Q5 v15（含 DFlash2 v15 零损等价版 · KL=0）" : m.name;
    html += `<div style="margin-bottom:14px;"><div style="font-size:13px;font-weight:700;color:${{m.color}};">${{label}} — ${{ok.toFixed(1)}} / ${{items.length}} (${{(100*ok/Math.max(1,items.length)).toFixed(1)}}%)</div>`;
    html += `<div class="matrix-grid">`;
    items.forEach(it => {{
      const cls = it.s >= 0.99 ? "q-ok" : (it.s > 0 ? "q-half" : "q-no");
      const tag = it.cat ? (it.cat==="reasoning"?"R":"L") + it.idx : "#" + it.idx;
      const ttl = it.title ? ` (${{it.title}})` : "";
      html += `<div class="q-cell ${{cls}}" title="${{tag}}${{ttl}}: score=${{it.s}}, ${{it.ct}}t / ${{it.dt}}s">${{tag}}<div style="font-size:10px;font-weight:500;">${{it.s>=0.99?"✓":(it.s>0?it.s:"✗")}}</div></div>`;
    }});
    html += `</div></div>`;
  }});
  box.innerHTML = html;
}}

renderRadar(); renderBars(); renderPareto(); renderTable(); renderMem(); renderDrill();
</script>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"Wrote interactive HTML dashboard -> {OUT_HTML} ({len(HTML)//1024} KB)")
