import base64, json, os, re, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.expanduser("~/llm/bench"))
import eval_livebench as el
import eval_proxies as ep

SUITE_DIR = os.path.expanduser("~/llm/bench/official_qwen4_suite")
SERVE_PY = os.path.expanduser("~/.local/share/strata/terminal/0.1.75.2/serve/server.py")
PY_SERVE = os.path.expanduser("~/.local/share/strata/terminal/0.1.75.2/python/bin/python3")
PORT = 8080
BASE_URL = f"http://127.0.0.1:{PORT}"

MODELS = {
    "hybrid192k_v7": {
        "label": "Hybrid192K-v7 (strata-v11)",
        "cfg": os.path.expanduser("~/llm/strata-metal-custom/qwen4-hybrid-192k.json"),
        "model": "qwen4-35b-a3b-balanced",
    },
    "balanced_192k": {
        "label": "Balanced 192K (22.6 GB QAT)",
        "cfg": os.path.expanduser("~/llm/strata-metal-custom/qwen4-balanced-192k.json"),
        "model": "qwen4-35b-a3b-balanced",
    },
    "compact_256k": {
        "label": "Compact 256K (11.5 GB)",
        "cfg": os.path.expanduser("~/llm/strata-metal-custom/qwen4-256k-vision.json"),
        "model": "qwen4-35b-a3b-compact",
    },
}

def ask(model, messages, max_tokens=6144, temp=0.6, effort="medium", timeout=480):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "reasoning_effort": effort,
    }).encode()
    req = urllib.request.Request(f"{BASE_URL}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
        dt = time.time() - t0
        msg = d["choices"][0]["message"]
        txt = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        u = d.get("usage", {})
        ct = u.get("completion_tokens", 0)
        pt = u.get("prompt_tokens", 0)
        return txt, rc, ct, pt, dt
    except Exception as e:
        return f"ERROR: {e}", "", 0, 0, time.time() - t0

def extract_boxed(text):
    # Robust nested-brace \boxed{...} extractor, returns list of matches
    out = []
    idx = 0
    while True:
        pos = text.find("\\boxed{", idx)
        if pos < 0: break
        depth = 0
        start = pos + 7
        for j in range(start, len(text)):
            if text[j] == "{": depth += 1
            elif text[j] == "}":
                if depth == 0:
                    out.append(text[start:j].strip())
                    idx = j + 1
                    break
                depth -= 1
        else:
            break
    return out

def grade_gpqa(resp, gt):
    gt = gt.strip().upper()
    boxes = extract_boxed(resp)
    for b in reversed(boxes):
        m = re.search(r"\b([ABCD])\b", b.upper())
        if m: return 1.0 if m.group(1) == gt else 0.0
    # Fallback: explicit answer patterns near the end
    tail = resp[-600:]
    for pat in [
        r"(?:final\s+answer|answer|choice|option)\s*(?:is|:)?\s*\*{0,2}\(?([ABCD])\)?\*{0,2}\b",
        r"\*\*([ABCD])\*\*",
        r"^\s*([ABCD])(?:[\.\)\s]|$)",
    ]:
        ms = re.findall(pat, tail, re.I | re.M)
        if ms: return 1.0 if ms[-1].upper() == gt else 0.0
    return 0.0

def grade_int(resp, gt):
    gt_i = int(str(gt).strip())
    boxes = extract_boxed(resp)
    for b in reversed(boxes):
        clean = re.sub(r"\\text\{[^}]*\}|\\[,;! ]|[$,%\s]", "", b)
        m = re.findall(r"-?\d+", clean)
        if m:
            try: return 1.0 if int(m[-1]) == gt_i else 0.0
            except Exception: pass
    # Fallback: last bold or final line integer
    tail = resp[-400:]
    ms = re.findall(r"\*\*(-?\d+)\*\*", tail)
    if ms:
        try: return 1.0 if int(ms[-1]) == gt_i else 0.0
        except Exception: pass
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if lines:
        m = re.findall(r"-?\d+", lines[-1])
        if m:
            try: return 1.0 if int(m[-1]) == gt_i else 0.0
            except Exception: pass
    return 0.0

def start_model(key):
    subprocess.run([os.path.expanduser("~/llm/run-qwen4.sh"), "--stop"], check=False, capture_output=True)
    time.sleep(2.0)
    info = MODELS[key]
    cfg = json.load(open(info["cfg"]))
    elog = f"{SUITE_DIR}/{key}.engine.log"
    slog = f"{SUITE_DIR}/{key}.server.log"
    cfg["log"] = elog
    cfg["port"] = PORT
    cfg_p = f"{SUITE_DIR}/{key}.runtime.json"
    for p in (elog, slog):
        if os.path.exists(p): os.remove(p)
    json.dump(cfg, open(cfg_p, "w"), indent=2)
    env = {**os.environ, **cfg.get("env", {})}
    sf = open(slog, "w")
    proc = subprocess.Popen(
        [PY_SERVE, SERVE_PY, "--engine", "strata", "--config", cfg_p, "--host", "127.0.0.1", "--port", str(PORT), "--no-api-key"],
        env=env, stdout=sf, stderr=subprocess.STDOUT
    )
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            print(f"[{key}] SERVER EXITED EARLY!\n" + open(slog).read()[-1200:], flush=True)
            sys.exit(1)
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.4)
    else:
        proc.kill(); print(f"[{key}] TIMEOUT!", flush=True); sys.exit(1)

    vram_mib = None
    opts_line = ""
    for l in open(elog):
        m = re.search(r"(\d+) MiB of VRAM free", l)
        if m: vram_mib = int(m.group(1))
        if "v11 opts:" in l: opts_line = l.strip()
    print(f"\n================ STARTED {info['label']} (free_vram={vram_mib} MiB) ================", flush=True)
    if opts_line: print(" ", opts_line, flush=True)
    return proc, sf, elog, vram_mib

def run_model_suite(key):
    out_json = f"{SUITE_DIR}/results_{key}.json"
    res = json.load(open(out_json)) if os.path.exists(out_json) else {"key": key, "label": MODELS[key]["label"], "axes": {}, "speed": {}}
    model = MODELS[key]["model"]
    proc, sf, elog, vram_mib = start_model(key)
    res["free_vram_mib"] = vram_mib

    def save():
        open(out_json, "w").write(json.dumps(res, ensure_ascii=False, indent=2))

    try:
        # 0. Speed probe: warmup + 220t C++ decode
        if "decode_220t_tps" not in res["speed"]:
            ask(model, [{"role": "user", "content": "Hi"}], max_tokens=8, temp=0.0, effort="low")
            _, _, ct, _, dt = ask(model, [{"role": "user", "content": "Explain lock-free ring buffers in C++20 with acquire-release memory ordering and a concise implementation."}], max_tokens=220, temp=0.0, effort="low")
            # Parse exact engine decode tps from last generated line
            eng_tps = ct / max(0.1, dt)
            for l in reversed(open(elog).readlines()):
                m = re.search(r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", l)
                if m and int(m.group(1)) >= 100:
                    eng_tps = float(m.group(3)); break
            res["speed"]["decode_220t_tps"] = round(eng_tps, 2)
            print(f"  [SPEED] 220t decode = {eng_tps:.1f} tok/s", flush=True)
            save()

        # 1. GPQA Diamond (30 stratified official questions: step=6 over 198)
        if "gpqa_diamond" not in res["axes"]:
            gpqa = json.load(open(f"{SUITE_DIR}/gpqa_diamond_raw.json"))
            subset = [gpqa[i * 6] for i in range(30)]
            items, tot_s, tot_ct, tot_dt = [], 0.0, 0, 0.0
            print(f"\n--- [{key}] AXIS 1: GPQA Diamond (30 stratified official Qs) ---", flush=True)
            for idx, row in enumerate(subset):
                prompt = row["question"] + "\n\nSelect the single best option (A, B, C, or D). Put your final choice letter inside \\boxed{X}."
                txt, _, ct, _, dt = ask(model, [{"role": "user", "content": prompt}], max_tokens=6144, temp=0.6, effort="medium")
                sc = grade_gpqa(txt, row["answer"])
                tot_s += sc; tot_ct += ct; tot_dt += dt
                items.append({"idx": idx, "gt": row["answer"], "score": sc, "ct": ct, "dt": round(dt, 1)})
                print(f"  [GPQA {idx+1:2d}/30] score={sc:.0f} (gt={row['answer']}) | {ct}t/{dt:.1f}s ({ct/max(0.1,dt):.1f} tok/s) | run={100*tot_s/(idx+1):.1f}%", flush=True)
            res["axes"]["gpqa_diamond"] = {
                "pct": round(100.0 * tot_s / len(subset), 2), "correct": tot_s, "total": len(subset),
                "avg_tps": round(tot_ct / max(0.1, tot_dt), 2), "items": items
            }
            print(f"==> [{key}] GPQA Diamond: {res['axes']['gpqa_diamond']['pct']:.1f}% ({tot_s:.0f}/30) @ {res['axes']['gpqa_diamond']['avg_tps']:.1f} tok/s", flush=True)
            save()

        # 2. AIME 2025-I (All 15 official problems)
        if "aime25" not in res["axes"]:
            aime = json.load(open(f"{SUITE_DIR}/aime25_raw.json"))[:15]
            items, tot_s, tot_ct, tot_dt = [], 0.0, 0, 0.0
            print(f"\n--- [{key}] AXIS 2: AIME 2025-I (All 15 official problems) ---", flush=True)
            for idx, row in enumerate(aime):
                prompt = row["question"] + "\n\nSolve the problem step by step. Put your final integer answer (between 0 and 999) inside \\boxed{}."
                txt, _, ct, _, dt = ask(model, [{"role": "user", "content": prompt}], max_tokens=8192, temp=0.6, effort="medium")
                sc = grade_int(txt, row["answer"])
                tot_s += sc; tot_ct += ct; tot_dt += dt
                items.append({"idx": idx, "gt": row["answer"], "score": sc, "ct": ct, "dt": round(dt, 1)})
                print(f"  [AIME25 {idx+1:2d}/15] score={sc:.0f} (gt={row['answer']}) | {ct}t/{dt:.1f}s ({ct/max(0.1,dt):.1f} tok/s) | run={100*tot_s/(idx+1):.1f}%", flush=True)
            res["axes"]["aime25"] = {
                "pct": round(100.0 * tot_s / len(aime), 2), "correct": tot_s, "total": len(aime),
                "avg_tps": round(tot_ct / max(0.1, tot_dt), 2), "items": items
            }
            print(f"==> [{key}] AIME 2025-I: {res['axes']['aime25']['pct']:.1f}% ({tot_s:.0f}/15) @ {res['axes']['aime25']['avg_tps']:.1f} tok/s", flush=True)
            save()

        # 3. LiveCodeBench (15 official LCB_generation problems, real Python execution)
        if "livecodebench" not in res["axes"]:
            lb = json.load(open(el.SUBSET))
            rows = lb["coding"][:15]
            items, tot_s, tot_ct, tot_dt = [], 0.0, 0, 0.0
            print(f"\n--- [{key}] AXIS 3: LiveCodeBench (15 executable problems) ---", flush=True)
            for idx, row in enumerate(rows):
                txt, _, ct, _, dt = ask(model, [{"role": "user", "content": row["turns"][0]}], max_tokens=6144, temp=0.6, effort="medium")
                sc = el.grade_coding(txt, row)
                tot_s += sc; tot_ct += ct; tot_dt += dt
                items.append({"idx": idx, "title": row.get("question_title", ""), "score": sc, "ct": ct, "dt": round(dt, 1)})
                print(f"  [LCB {idx+1:2d}/15] score={sc:.1f} | {ct}t/{dt:.1f}s ({ct/max(0.1,dt):.1f} tok/s) | run={100*tot_s/(idx+1):.1f}%", flush=True)
            res["axes"]["livecodebench"] = {
                "pct": round(100.0 * tot_s / len(rows), 2), "correct": tot_s, "total": len(rows),
                "avg_tps": round(tot_ct / max(0.1, tot_dt), 2), "items": items
            }
            print(f"==> [{key}] LiveCodeBench: {res['axes']['livecodebench']['pct']:.1f}% ({tot_s:.1f}/15) @ {res['axes']['livecodebench']['avg_tps']:.1f} tok/s", flush=True)
            save()

        # 4. LiveBench Reasoning (8) + Language (8) = 16 official questions
        if "livebench_rl" not in res["axes"]:
            lb = json.load(open(el.SUBSET))
            items, tot_s, tot_ct, tot_dt = [], 0.0, 0, 0.0
            r_s, l_s = 0.0, 0.0
            print(f"\n--- [{key}] AXIS 4: LiveBench Reasoning (8) + Language (8) ---", flush=True)
            for cat, n_q in [("reasoning", 8), ("language", 8)]:
                for idx, row in enumerate(lb[cat][:n_q]):
                    txt, _, ct, _, dt = ask(model, [{"role": "user", "content": row["turns"][0]}], max_tokens=6144, temp=0.6, effort="medium")
                    sc = el.grade_reasoning(txt, row.get("ground_truth", "")) if cat == "reasoning" else el.grade_language(txt, row.get("ground_truth", ""))
                    tot_s += sc; tot_ct += ct; tot_dt += dt
                    if cat == "reasoning": r_s += sc
                    else: l_s += sc
                    items.append({"cat": cat, "idx": idx, "score": sc, "ct": ct, "dt": round(dt, 1)})
                    print(f"  [LB/{cat:9s} #{idx}] score={sc:.1f} | {ct}t/{dt:.1f}s ({ct/max(0.1,dt):.1f} tok/s)", flush=True)
            res["axes"]["livebench_rl"] = {
                "pct": round(100.0 * tot_s / 16.0, 2), "correct": tot_s, "total": 16,
                "reasoning_pct": round(100.0 * r_s / 8.0, 2), "language_pct": round(100.0 * l_s / 8.0, 2),
                "avg_tps": round(tot_ct / max(0.1, tot_dt), 2), "items": items
            }
            print(f"==> [{key}] LiveBench R+L: {res['axes']['livebench_rl']['pct']:.1f}% (Reas {r_s:.1f}/8, Lang {l_s:.1f}/8) @ {res['axes']['livebench_rl']['avg_tps']:.1f} tok/s", flush=True)
            save()

        # 5. Engineering & Tool-Use Agent (GameEngine C++20 3 + Terminal Agent 2 + Design 4 = 9)
        if "agent_eng" not in res["axes"]:
            print(f"\n--- [{key}] AXIS 5: Engineering & Tool-Use Agent (C++20 / Terminal / Design) ---", flush=True)
            g_ok, g_tot = ep.run_game_proxy(BASE_URL, model, effort="medium")
            t_ok, t_tot = ep.run_terminal_proxy(BASE_URL, model, effort="medium")
            d_ok, d_tot = ep.run_design_proxy(BASE_URL, model, effort="medium")
            tot_ok = g_ok + t_ok + d_ok; tot_n = g_tot + t_tot + d_tot
            res["axes"]["agent_eng"] = {
                "pct": round(100.0 * tot_ok / tot_n, 2), "correct": tot_ok, "total": tot_n,
                "game_cpp": f"{g_ok}/{g_tot}", "terminal": f"{t_ok}/{t_tot}", "design": f"{d_ok}/{d_tot}",
            }
            print(f"==> [{key}] Agent/Eng: {res['axes']['agent_eng']['pct']:.1f}% (Game={g_ok}/{g_tot}, Term={t_ok}/{t_tot}, Design={d_ok}/{d_tot})", flush=True)
            save()

        # 6. 192K Long-Context Needle (4K, 11K, 32K, 64K) + Vision ChartQA (5 PNGs)
        if "longctx_vision" not in res["axes"]:
            print(f"\n--- [{key}] AXIS 6: 192K Long-Context (4K-64K Needle) + Vision ChartQA (5 PNGs) ---", flush=True)
            needles = [
                ("4K",  110, 110, "ZEBRA-7391-QUARTZ"),
                ("11K", 310, 310, "FALCON-8842-NOVA"),
                ("32K", 600, 1100, "COBALT-4917-PRISM"),
                ("64K", 1600, 1800, "TITAN-6053-AURORA"),
            ]
            unit = "The quick brown fox jumps over the lazy dog near the quiet river bank every autumn morning. "
            n_hits, n_items = 0, []
            for lbl, r1, r2, code in needles:
                p = f"{unit * r1}\nIMPORTANT FACT: The secret system passcode is {code}.\n{unit * r2}\nWhat is the exact secret system passcode? Reply with ONLY the passcode."
                txt, rc, ct, pt, dt = ask(model, [{"role": "user", "content": p}], max_tokens=256, temp=0.0, effort="low", timeout=600)
                hit = 1.0 if code in txt else 0.0
                n_hits += hit
                # Parse exact prefill speed from engine log
                pf_tps, dec_tps = 0.0, 0.0
                for l in reversed(open(elog).readlines()):
                    m = re.search(r"read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", l)
                    if m:
                        pf_tps, dec_tps = float(m.group(2)), float(m.group(5)); break
                n_items.append({"len": lbl, "pt": pt, "hit": hit, "pf_tps": pf_tps, "dec_tps": dec_tps})
                print(f"  [Needle {lbl:3s} ({pt:5d}t)] hit={bool(hit)} | prefill={pf_tps:.1f} tok/s | decode={dec_tps:.1f} tok/s", flush=True)

            charts = json.load(open(f"{SUITE_DIR}/vision_charts/charts.json"))
            v_hits, v_items = 0, []
            for ch in charts:
                b64 = base64.b64encode(open(ch["path"], "rb").read()).decode("ascii")
                msgs = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": ch["question"]},
                ]}]
                txt, _, ct, _, dt = ask(model, msgs, max_tokens=2048, temp=0.0, effort="medium")
                sc = grade_int(txt, ch["answer"])
                v_hits += sc
                v_items.append({"id": ch["id"], "gt": ch["answer"], "score": sc, "ct": ct, "dt": round(dt, 1)})
                print(f"  [Vision {ch['id']:14s}] score={sc:.0f} (gt={ch['answer']}) | {ct}t/{dt:.1f}s ({ct/max(0.1,dt):.1f} tok/s)", flush=True)

            tot_ok = n_hits + v_hits
            res["axes"]["longctx_vision"] = {
                "pct": round(100.0 * tot_ok / 9.0, 2), "correct": tot_ok, "total": 9,
                "needle_pct": round(100.0 * n_hits / 4.0, 2), "vision_pct": round(100.0 * v_hits / 5.0, 2),
                "needles": n_items, "vision": v_items
            }
            res["speed"]["prefill_4k_tps"] = n_items[0]["pf_tps"]
            res["speed"]["prefill_11k_tps"] = n_items[1]["pf_tps"]
            res["speed"]["prefill_32k_tps"] = n_items[2]["pf_tps"]
            res["speed"]["prefill_64k_tps"] = n_items[3]["pf_tps"]
            print(f"==> [{key}] LongCtx+Vision: {res['axes']['longctx_vision']['pct']:.1f}% (Needle {n_hits:.0f}/4, Vision {v_hits:.0f}/5)", flush=True)
            save()

        # Overall average across 6 axes
        ax_vals = [res["axes"][k]["pct"] for k in ("gpqa_diamond", "aime25", "livecodebench", "livebench_rl", "agent_eng", "longctx_vision")]
        res["overall_6axis_pct"] = round(sum(ax_vals) / len(ax_vals), 2)
        save()
        print(f"\n*** COMPLETED {MODELS[key]['label']}: 6-Axis Overall = {res['overall_6axis_pct']:.1f}% | 220t Decode = {res['speed'].get('decode_220t_tps')} tok/s ***\n", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        sf.close()
        time.sleep(2.0)

if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["hybrid192k_v7", "compact_256k", "balanced_192k"]
    for t in targets:
        run_model_suite(t)
