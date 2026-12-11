import json, os, random, urllib.request

OUT_DIR = os.path.expanduser("~/llm/bench/official_qwen4_suite")
os.makedirs(OUT_DIR, exist_ok=True)

def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def fetch_hf_rows(dataset, config, split, n_max=100):
    rows = []
    offset = 0
    while len(rows) < n_max:
        length = min(100, n_max - len(rows))
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        d = fetch_json(url)
        batch = d.get("rows", [])
        if not batch: break
        rows.extend([x["row"] for x in batch])
        offset += len(batch)
        if len(batch) < length: break
    return rows

# 1. GPQA Diamond (try public mirrors first since Idavidrein/gpqa is gated)
gpqa_rows = []
for ds, cfg, sp in [
    ("fingertap/GPQA-Diamond", "default", "test"),
    ("hendrydong/gpqa_diamond", "default", "test"),
    ("evalscope/gpqa_diamond", "default", "test"),
    ("Wanfq/gpqa", "gpqa_diamond", "train"),
]:
    try:
        gpqa_rows = fetch_hf_rows(ds, cfg, sp, 198)
        if gpqa_rows:
            print(f"[GPQA] Loaded {len(gpqa_rows)} rows from {ds} ({cfg}/{sp}), keys={list(gpqa_rows[0].keys())}")
            break
    except Exception as e:
        print(f"[GPQA] {ds} failed: {e}")

if gpqa_rows:
    open(f"{OUT_DIR}/gpqa_diamond_raw.json", "w").write(json.dumps(gpqa_rows, ensure_ascii=False, indent=2))

# 2. AIME 2025 (official 30 problems: 15 AIME I + 15 AIME II)
aime_rows = []
for ds, cfg, sp in [
    ("math-ai/aime25", "default", "test"),
    ("opencompass/AIME2025", "AIME2025-I", "test"),
    ("yentinglin/aime_2025", "default", "train"),
    ("AI-MO/aimo-validation-aime", "default", "train"),
]:
    try:
        aime_rows = fetch_hf_rows(ds, cfg, sp, 30)
        if aime_rows:
            print(f"[AIME25] Loaded {len(aime_rows)} rows from {ds} ({cfg}/{sp}), keys={list(aime_rows[0].keys())}")
            break
    except Exception as e:
        print(f"[AIME25] {ds} failed: {e}")

if aime_rows:
    open(f"{OUT_DIR}/aime25_raw.json", "w").write(json.dumps(aime_rows, ensure_ascii=False, indent=2))
