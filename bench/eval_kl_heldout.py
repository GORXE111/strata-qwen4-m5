import json, math, os, subprocess, sys, time

BENCH = os.path.expanduser("~/llm/bench")
BASE_B192 = os.path.expanduser("~/llm/strata-metal-custom/qwen4-balanced-192k.json")
TOK_DIR = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/metal/balanced/pack/tokenizer")
REF_TSV = f"{BENCH}/kl_heldout_ref.tsv"

HELDOUT_TEXT = """<|im_start|>user
Implement a C++20 header-only quaternion SLERP and BVH SAH split function. Derive Hamilton multiplication carefully and handle shortest-arc sign flips.<|im_end|>
<|im_start|>assistant
<think>
Let's derive the Hamilton product of two quaternions a=(aw, ax, ay, az) and b=(bw, bx, by, bz) cleanly:
w = aw*bw - ax*bx - ay*by - az*bz
x = aw*bx + ax*bw + ay*bz - az*by
y = aw*by - ax*bz + ay*bw + az*bx
z = aw*bz + ax*by - ay*bx + az*bw
Check i*j: a=(0,1,0,0), b=(0,0,1,0) -> w=0, x=0, y=0, z=1*1=1 (k). Correct!
For SLERP(a, b, t): compute dot = a.w*b.w + a.x*b.x + a.y*b.y + a.z*b.z. If dot < 0, negate b and dot so we take the shortest arc. If dot > 0.999999, fall back to normalized linear interpolation to avoid sin(theta) division by zero.
</think>
```cpp
#pragma once
#include <cmath>
struct Quat { double w, x, y, z; };
inline Quat quat_mul(Quat a, Quat b) {
    return {
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w
    };
}
```
<|im_end|>
<|im_start|>user
In Rust, explain why a naive lock-free Treiber stack suffers from the ABA problem and write a minimal epoch-based reclamation sketch.<|im_end|>
<|im_start|>assistant
The ABA problem occurs when thread T1 reads head = A (with next = B), gets preempted, and thread T2 pops A, pops B, frees A, allocates a new node at the same address A with next = C, and pushes it. T1's CAS(head, A, B) succeeds erroneously, corrupting the stack with a dangling pointer B. Using an epoch guard defers freeing retired nodes until all threads advance past the retirement epoch:
```rust
use std::sync::atomic::{AtomicPtr, Ordering};
pub struct Node<T> { pub val: T, pub next: *mut Node<T> }
pub struct Stack<T> { head: AtomicPtr<Node<T>> }
impl<T> Stack<T> {
    pub fn push(&self, val: T) {
        let n = Box::into_raw(Box::new(Node { val, next: std::ptr::null_mut() }));
        loop {
            let h = self.head.load(Ordering::Acquire);
            unsafe { (*n).next = h; }
            if self.head.compare_exchange_weak(h, n, Ordering::Release, Ordering::Relaxed).is_ok() { break; }
        }
    }
}
```
<|im_end|>
<|im_start|>user
Prove that for every positive integer n, sum_{k=0}^{n} C(n, k)^2 = C(2n, n), and compute the exact value for n = 10.<|im_end|>
<|im_start|>assistant
Proof by double counting (Vandermonde's identity): choose a committee of n people from n engineers and n designers (2n people total). The total number of ways is C(2n, n). Equivalently, partition by the number k of engineers chosen (0 <= k <= n); we pick k engineers in C(n, k) ways and n - k designers in C(n, n - k) = C(n, k) ways, giving sum_{k=0}^{n} C(n, k)^2 = C(2n, n). For n = 10, C(20, 10) = 20! / (10! 10!) = 184756.
<|im_end|>
<|im_start|>user
请解释 Raft 共识协议中的 ReadIndex 线性一致读优化为什么不需要写日志就能保证不读到旧领导者的陈旧状态。<|im_end|>
<|im_start|>assistant
ReadIndex 的核心分为两步：第一，Leader 收到读请求时记录当前的 commitIndex 作为 readIndex，并向集群广播一轮轻量心跳；只要收到超过半数节点的响应，就能证明自己在这一刻仍然是合法 Leader（不存在更高任期的新 Leader 已经提交了更新的写操作）。第二，Leader 等待本地状态机的 applyIndex 追赶到至少 readIndex 后再执行本地读。这样既省去了将读请求写入 Raft 日志并落盘刷写 SSD 的开销，又严格满足线性一致性。
<|im_end|>
<|im_start|>user
Write a short Python asyncio producer-consumer pipeline with bounded Queue backpressure and graceful sentinel shutdown.<|im_end|>
<|im_start|>assistant
```python
import asyncio

async def pipeline(items, maxsize=16):
    q = asyncio.Queue(maxsize=maxsize)
    out = []
    async def producer():
        for x in items:
            await q.put(x)
        await q.put(None)
    async def consumer():
        while (x := await q.get()) is not None:
            out.append(x * x)
            q.task_done()
        q.task_done()
    await asyncio.gather(producer(), consumer())
    return out
```
<|im_end|>"""

def ensure_ids():
    p_path = f"{BENCH}/kl_heldout_prompt_ids.txt"
    f_path = f"{BENCH}/kl_heldout_follow_ids.txt"
    if os.path.exists(p_path) and os.path.exists(f_path):
        return open(p_path).read().strip(), [x for x in open(f_path).read().strip().split(",") if x]
    import pathlib, strata_tokenizer as ST
    tpath = pathlib.Path(TOK_DIR)
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items(): tokens[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tpath / "token_type.json").read_text())
    tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
    ids = tok.encode(HELDOUT_TEXT)
    # First 64 tokens as prompt, remaining ~700 tokens as teacher-forced decode steps!
    p_ids = ",".join(str(x) for x in ids[:64])
    f_ids = [str(x) for x in ids[64:]]
    open(p_path, "w").write(p_ids)
    open(f_path, "w").write(",".join(f_ids))
    print(f"[heldout] tokenized {len(ids)} tokens (prompt=64, eval={len(f_ids)})", flush=True)
    return p_ids, f_ids

def load_lp(path):
    rows = []
    with open(path) as f:
        for ln in f:
            parts = ln.strip().split("\t")
            if len(parts) < 9: continue
            pos, tgt, lp, am = int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
            top = {}
            for kv in parts[8:]:
                if ":" in kv:
                    k, v = kv.split(":", 1)
                    top[int(k)] = float(v)
            rows.append((pos, tgt, lp, am, top))
    return rows

def compare_kl(ref_rows, cand_rows):
    n = min(len(ref_rows), len(cand_rows))
    if n == 0: return {}
    kl_sum = top1 = top5 = 0.0
    nll_ref = nll_cand = 0.0
    for i in range(n):
        _, _, lp_r, am_r, top_r = ref_rows[i]
        _, _, lp_c, am_c, top_c = cand_rows[i]
        nll_ref -= lp_r
        nll_cand -= lp_c
        if am_r == am_c: top1 += 1
        top5_c = sorted(top_c.items(), key=lambda x: -x[1])[:5]
        if any(k == am_r for k, _ in top5_c): top5 += 1
        min_c = min(top_c.values()) - 1.5 if top_c else -20.0
        kl_i = p_sum = 0.0
        for tok, lr in top_r.items():
            pr = math.exp(lr)
            lc = top_c.get(tok, min_c)
            kl_i += pr * (lr - lc)
            p_sum += pr
        kl_sum += max(0.0, kl_i / max(1e-6, p_sum))
    return {
        "n": n, "kl": kl_sum / n, "top1_pct": 100.0 * top1 / n, "top5_pct": 100.0 * top5 / n,
        "ppl_ref": math.exp(nll_ref / n), "ppl_cand": math.exp(nll_cand / n),
        "ppl_delta_pct": 100.0 * (math.exp(nll_cand / n) / math.exp(nll_ref / n) - 1.0),
    }

def run_eval(name, sx_path, gguf_path, exe_path, out_override=None, stream_gb=None):
    p_ids, f_ids = ensure_ids()
    out_tsv = out_override or f"{BENCH}/kl_ho_{name}.tsv"
    if os.path.exists(out_tsv): os.remove(out_tsv)
    with open(BASE_B192) as f: cfg = json.load(f)
    env = os.environ.copy()
    env.update(cfg["env"])
    if stream_gb is not None:
        env["STRATA_METAL_SX_ARENA_GB"] = str(stream_gb)
    else:
        env.pop("STRATA_METAL_SX_ARENA_GB", None)
    env["STRATA_METAL_SX_FILE"] = sx_path
    env["STRATA_METAL_LOGPOS"] = out_tsv
    args = [exe_path]
    skip_next = False
    for a in cfg["args"]:
        if skip_next: skip_next = False; continue
        if a in ("--vision", "--serve"): continue
        if a in ("--spec", "--max-context", "--conversation-cache-mib"): skip_next = True; continue
        if a in ("--native", "--native-dense-gguf"):
            args.append(a); args.append(gguf_path); skip_next = True; continue
        args.append(a)
    args += ["--max-context", "4096", "--spec", "2", "--suffix-draft", "0",
             "--tokens", p_ids, "--spec-follow", f"{BENCH}/kl_heldout_follow_ids.txt",
             "--max-new", str(min(700, len(f_ids))), "--temperature", "0"]
    t0 = time.time()
    p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    if p.returncode != 0 or not os.path.exists(out_tsv):
        print(f"[{name:18s}] FAILED rc={p.returncode}: {p.stderr[-300:]}", flush=True)
        return None
    if out_tsv == REF_TSV:
        rows = load_lp(REF_TSV)
        ppl = math.exp(-sum(r[2] for r in rows) / len(rows))
        print(f"[REF_Balanced_HO   ] n={len(rows)} | PPL_ref={ppl:.3f} ({dt:.1f}s)", flush=True)
        return rows
    res = compare_kl(load_lp(REF_TSV), load_lp(out_tsv))
    print(f"[{name:18s}] HO_KL={res['kl']:.4f} | Top1={res['top1_pct']:.1f}% | Top5={res['top5_pct']:.1f}% | "
          f"PPL={res['ppl_cand']:.3f} (ref {res['ppl_ref']:.3f}, {res['ppl_delta_pct']:+.1f}%) | n={res['n']} ({dt:.1f}s)", flush=True)
    return res

if __name__ == "__main__":
    exe = os.path.expanduser("~/llm/strata-metal-custom/strata")
    g_q8 = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/metal/balanced/Balanced-rot-q4_0.gguf")
    g_q5 = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/metal/balanced/Balanced-rot-q4_0-hcq5-rf32.gguf")
    bal = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Balanced.strata")
    v2b = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Hybrid192K-v2.strata")
    v4g = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Hybrid192K-v4.strata")
    v4u = os.path.expanduser("~/llm/bench/V4U_unweighted_886.strata")

    if not os.path.exists(REF_TSV):
        run_eval("ref", bal, g_q8, exe, out_override=REF_TSV, stream_gb=7.5)
    run_eval("V2B_Q8HC", v2b, g_q8, exe)
    run_eval("V2B_Q5HC", v2b, g_q5, exe)
    run_eval("V4G_AWQ_Q5HC", v4g, g_q5, exe)
    if os.path.exists(v4u):
        run_eval("V4U_noAWQ_Q5HC", v4u, g_q5, exe)
