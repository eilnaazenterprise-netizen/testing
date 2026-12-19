#!/usr/bin/env python3
"""Bench runner for the repetition-loop experiment.

Phases (set in .github/bench.yml):
  baseline - run the model on this shard's problems x trials, detect repetition
             loops, and attribute them to attention heads (proposed_plan.json)
  post     - apply the edit_plan (direct weight surgery, NO training), rebuild
             the GGUF, and retry the exact same problems x trials

Shard i takes problems where index % shards == i.
Everything is written under ci-output/bench_r<round>_s<shard>_<run_id>/.
"""
import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "bench_build"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def jload(path):
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------
# repetition detection
# --------------------------------------------------------------------------
def find_char_repeat(text, lo=6, hi=64, times=3):
    """Unit of 6..64 chars appearing >=3 times consecutively."""
    n = len(text)
    for L in range(lo, hi + 1):
        i, max_i = 0, n - L * times
        while i <= max_i:
            if text[i] == text[i + L] == text[i + 2 * L]:
                u = text[i:i + L]
                if len(set(u)) >= 2 and any(c.isalnum() for c in u) and \
                   text[i + L:i + 2 * L] == u and text[i + 2 * L:i + 3 * L] == u:
                    return u, i
            i += 1
    return None, -1


def find_line_repeat(text, min_len=20, times=3):
    prev, run = None, 0
    for raw in text.splitlines():
        line = raw.strip()
        # require real content: enough length AND enough alphanumerics, so
        # decorative separators (=====, -----) never count as loops
        if len(line) < min_len or sum(c.isalnum() for c in line) < 8:
            prev, run = None, 0
            continue
        if line == prev:
            run += 1
        else:
            prev, run = line, 1
        if run >= times:
            return line, "consecutive"
    return None, None


def detect_loop(text, finish_reason):
    types, unit = [], None

    cu, _pos = find_char_repeat(text or "")
    if cu:
        types.append("char_repeat")
        unit = cu

    lr, _d = find_line_repeat(text or "")
    if lr:
        types.append("line_repeat")
        if unit is None:
            unit = lr

    words = re.findall(r"\S+", text or "")
    ratio = 0.0
    if len(words) >= 20:
        ngs = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        if ngs:
            ratio = 1.0 - len(set(ngs)) / len(ngs)
    hit_max = finish_reason == "length"
    if hit_max:
        types.append("hit_max_tokens")

    loop = bool(cu) or bool(lr) or (ratio > 0.55 and hit_max)

    lines = [l.strip() for l in (text or "").splitlines() if len(l.strip()) >= 20]
    line_counts = Counter(lines)
    return {
        "loop": loop,
        "types": types,
        "unit": (unit or "")[:300],
        "metrics": {
            "n_words": len(words),
            "ngram4_ratio": round(ratio, 3),
            "hit_max_tokens": hit_max,
            "finish_reason": finish_reason,
            "n_lines": (text or "").count("\n") + 1,
            "max_identical_line_count": max(line_counts.values()) if line_counts else 0,
        },
    }


# --------------------------------------------------------------------------
# llama.cpp inference with the user's exact settings
# --------------------------------------------------------------------------
def make_llm(cfg, model_path):
    from llama_cpp import Llama
    return Llama(
        model_path=model_path,
        n_ctx=cfg["n_ctx"],
        n_threads=4,
        n_threads_batch=4,
        n_batch=512,
        flash_attn=True,
        verbose=False,
    )


def one_trial(llm, cfg, problem, trial):
    t0 = time.time()
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": problem["prompt"]},
        ],
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
    )
    ch = resp["choices"][0]
    text = ch["message"].get("content") or ""
    finish = ch.get("finish_reason")
    usage = resp.get("usage") or {}
    loop = detect_loop(text, finish)
    return {
        "problem": problem["id"],
        "category": problem.get("category"),
        "trial": trial,
        "prompt": problem["prompt"],
        "finish_reason": finish,
        "tokens_generated": usage.get("completion_tokens"),
        "latency_s": round(time.time() - t0, 1),
        "output": text,
        "loop": loop,
    }


def run_trials(llm, cfg, mine, trials, subdir, out):
    """Run all trials, saving each result immediately (partial-safe)."""
    results, per_problem = [], {}
    for p in mine:
        per_problem[p["id"]] = {"trials": 0, "loops": 0}
    for p in mine:
        for t in range(trials):
            r = one_trial(llm, cfg, p, t)
            jdump(r, out / subdir / f"{p['id']}_t{t}.json")
            results.append({
                "problem": p["id"], "trial": t,
                "loop": r["loop"]["loop"], "types": r["loop"]["types"],
                "unit": r["loop"]["unit"][:80],
                "tokens": r["tokens_generated"], "finish": r["finish_reason"],
                "latency_s": r["latency_s"],
                "ngram4_ratio": r["loop"]["metrics"]["ngram4_ratio"],
            })
            per_problem[p["id"]]["trials"] += 1
            if r["loop"]["loop"]:
                per_problem[p["id"]]["loops"] += 1
            print(f"  [{subdir}] {p['id']} trial {t}: "
                  f"loop={r['loop']['loop']} types={r['loop']['types']} "
                  f"tokens={r['tokens_generated']} {r['latency_s']}s", flush=True)
    n_looped = sum(1 for r in results if r["loop"])
    summary = {
        "subdir": subdir,
        "n_problems": len(mine),
        "n_trials": len(results),
        "n_looped_trials": n_looped,
        "loop_rate": round(n_looped / max(1, len(results)), 3),
        "per_problem": per_problem,
        "trials": results,
    }
    jdump(summary, out / subdir / "shard_summary.json")
    md = [f"# {subdir} shard summary\n",
          f"- problems: {len(mine)}, trials: {len(results)}, "
          f"looped: {n_looped} ({summary['loop_rate']:.0%})\n",
          "| problem | loops/3 | types | unit (first 60 chars) |",
          "|---|---|---|---|"]
    for p in mine:
        pp = per_problem[p["id"]]
        first = next((r for r in results if r["problem"] == p["id"]), None)
        md.append(f"| {p['id']} | {pp['loops']}/{pp['trials']} | "
                  f"{','.join(first['types']) if first else '-'} | "
                  f"`{(first['unit'] if first else '')[:60]}` |")
    (out / subdir / "shard_summary.md").write_text("\n".join(md) + "\n")
    print(f"[{subdir}] looped trials: {n_looped}/{len(results)}", flush=True)
    return summary


# --------------------------------------------------------------------------
# attribution: layer logit-lens + self-reinforcement attention heads
# --------------------------------------------------------------------------
def load_attr_model(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_hf"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_hf"], torch_dtype=torch.float32,
        attn_implementation="eager")
    model.eval()
    return tok, model


def attribute_one(cfg, problem, unit, tok, model):
    import torch

    msgs = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": problem["prompt"]},
    ]
    input_ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt")

    loop_ids = set()
    u = (unit or "").strip()
    for variant in {u, u.strip("/.,;:")}:
        if variant and len(variant) >= 2:
            loop_ids.update(tok.encode(variant, add_special_tokens=False))
    loop_ids = {i for i in loop_ids if i > 0 and i != tok.eos_token_id}
    if not loop_ids:
        return {"id": problem["id"], "error": "could not map unit to token ids",
                "unit": u}

    with torch.no_grad():
        outp = model(input_ids, use_cache=True,
                     output_hidden_states=True, output_attentions=True)

    # keep only what we need from prefill (full attn is ~0.5 GB)
    attn_last = [a[0, :, -1, :].clone() for a in outp.attentions]
    hid_last = [h[0, -1, :].clone() for h in outp.hidden_states]
    next_id = outp.logits[:, -1, :].argmax(-1, keepdim=True)
    past = outp.past_key_values
    del outp
    gc.collect()

    # greedy decode with a rolling snapshot of the last few steps
    maxlen = 6
    snaps = []          # each: (hid_last list, attn_last list)
    streak = 0
    run_start_snap = None
    loop_id_list = sorted(loop_ids)
    hit_step = None
    step = 0
    while step < 96:
        # snapshot corresponding to the forward that produced next_id
        snap = (hid_last, attn_last)
        pred = int(next_id[0, 0])
        if pred in loop_ids:
            if streak == 0:
                run_start_snap = snap
            streak += 1
            if streak >= 3:
                hit_step = step
                break
        else:
            streak = 0
        snaps.append(snap)
        if len(snaps) > maxlen:
            snaps.pop(0)
        with torch.no_grad():
            outp = model(next_id, past_key_values=past, use_cache=True,
                         output_hidden_states=True, output_attentions=True)
        past = outp.past_key_values
        attn_last = [a[0, :, -1, :].clone() for a in outp.attentions]
        hid_last = [h[0, -1, :].clone() for h in outp.hidden_states]
        next_id = outp.logits[:, -1, :].argmax(-1, keepdim=True)
        del outp
        step += 1

    if run_start_snap is None:
        return {"id": problem["id"], "error": "loop did not start within 96 greedy tokens",
                "unit": u, "loop_ids": loop_id_list[:20]}

    hid_last, attn_last = run_start_snap

    # layer logit lens for the loop tokens
    lnf = model.model.norm
    lm_w = model.lm_head.weight
    vals = []
    with torch.no_grad():
        for h in hid_last:
            v = (lnf(h) @ lm_w.T)[0]
            vals.append(float(v[loop_id_list].max()))
    best_layer = max(range(len(vals)), key=lambda i: vals[i])
    jump_layer = max(range(1, len(vals)), key=lambda i: vals[i] - vals[i - 1])

    # self-reinforcement heads: attention mass from the last position onto
    # earlier positions that contain a loop token
    input_len = input_ids.shape[1]
    mask = torch.zeros(input_len, dtype=torch.bool)
    flat = input_ids[0]
    for lid in loop_ids:
        mask |= (flat == lid)
    if mask.sum() == 0:
        mask[-1] = True
    mask[-1] = False  # ignore the position we are predicting from

    cand = []
    for li, row in enumerate(attn_last):          # row: [heads, seq]
        total = row.sum(dim=1) + 1e-9
        s = row[:, mask].sum(dim=1)
        frac = s / total
        for h in range(row.shape[0]):
            cand.append((float(s[h]), float(frac[h]), li, h))
    cand.sort(reverse=True)

    return {
        "id": problem["id"],
        "unit": u[:200],
        "loop_ids": loop_ids and sorted(loop_ids)[:30],
        "hit_step": hit_step,
        "lens_vals": [round(v, 2) for v in vals],
        "best_layer": best_layer,
        "jump_layer": jump_layer,
        "top_heads": [[round(s, 4), round(f, 4), li, h]
                      for s, f, li, h in cand[:12]],
    }


def propose_plan(attribs):
    """Aggregate head scores across problems of this shard into a plan."""
    scores = {}
    for a in attribs:
        if "top_heads" not in a:
            continue
        for s, f, li, h in a["top_heads"]:
            key = (li, h)
            scores[key] = scores.get(key, 0.0) + s
    if not scores:
        return {"version": 1, "head_damp": [], "head_zero": [],
                "layer_damp": [], "lm_head_damp": [],
                "rationale": "no loop attribution data from this shard"}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    head_damp = [[li, h, 0.5] for (li, h), _ in ranked[:8]]
    head_damp += [[li, h, 0.75] for (li, h), _ in ranked[8:16]]
    return {
        "version": 1,
        "head_damp": head_damp,
        "head_zero": [],
        "layer_damp": [],
        "lm_head_damp": [],
        "rationale": f"top self-reinforcement heads from {len(attribs)} "
                     f"looped problems (shard-local, to be merged centrally)",
        "ranked_heads": [[li, h, round(sc, 4)] for (li, h), sc in ranked[:20]],
    }


def run_baseline(cfg, mine, trials, out):
    from huggingface_hub import hf_hub_download

    gguf = hf_hub_download(repo_id=cfg["model_gguf_repo"],
                           filename=cfg["model_gguf_file"])
    print(f"model: {gguf}", flush=True)
    llm = make_llm(cfg, gguf)
    summary = run_trials(llm, cfg, mine, trials, "baseline", out)
    del llm
    gc.collect()

    # attribute one looping trial per looping problem
    looped_ids = sorted({r["problem"] for r in summary["trials"] if r["loop"]})
    attribs = []
    if looped_ids:
        print(f"attributing loops for: {looped_ids}", flush=True)
        tok, model = load_attr_model(cfg)
        for pid in looped_ids:
            problem = next(p for p in mine if p["id"] == pid)
            unit = next((r["unit"] for r in summary["trials"]
                         if r["problem"] == pid and r["loop"] and r["unit"]),
                        "")
            try:
                a = attribute_one(cfg, problem, unit, tok, model)
            except Exception as e:  # keep going on single-problem failures
                traceback.print_exc()
                a = {"id": pid, "error": str(e)}
            attribs.append(a)
            jdump(a, out / "attribution" / f"{pid}.json")
            print(f"  attr {pid}: {a.get('error') or 'ok'} "
                  f"best_layer={a.get('best_layer')} "
                  f"top_head={(a.get('top_heads') or [[None]])[0]}", flush=True)
        del model, tok
        gc.collect()
    else:
        print("no loops detected in this shard - no attribution needed",
              flush=True)

    plan = propose_plan(attribs)
    jdump(plan, out / "proposed_plan.json")
    jdump({"attribution": attribs}, out / "attribution" / "all.json")
    print("proposed plan:", json.dumps(plan.get("head_damp")), flush=True)
    return summary


# --------------------------------------------------------------------------
# post: direct weight surgery -> GGUF -> retry the same problems
# --------------------------------------------------------------------------
def ensure_llamacpp():
    build = BUILD / "llama.cpp"
    if not (build / "convert_hf_to_gguf.py").exists():
        if build.exists():
            shutil.rmtree(build)
        subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp", str(build)],
            check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir",
                    "-q", "gguf", "sentencepiece", "protobuf"], check=True)
    bin_q = build / "build" / "bin" / "llama-quantize"
    if not bin_q.exists():
        subprocess.run(["cmake", "-B", "build", "-S", "."], cwd=build,
                       check=True)
        subprocess.run(
            ["cmake", "--build", "build", "--config", "Release", "-j", "4",
             "--target", "llama-quantize"],
            cwd=build, check=True)
    if not bin_q.exists():
        # older llama.cpp naming
        alt = build / "build" / "bin" / "quantize"
        if alt.exists():
            return build, alt
        raise RuntimeError("llama-quantize binary not found after build")
    return build, bin_q


def apply_plan(hf_dir, plan):
    """Direct tensor surgery - no gradients, no training."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    cfgj = json.loads((hf_dir / "config.json").read_text())
    heads = int(cfgj["num_attention_heads"])
    sp = hf_dir / "model.safetensors"
    with safe_open(str(sp), framework="pt") as f:
        meta = f.metadata()
    tensors = load_file(str(sp))
    applied = []

    for item in plan.get("head_damp") or []:
        layer, head, scale = int(item[0]), int(item[1]), float(item[2])
        w = tensors[f"model.layers.{layer}.self_attn.o_proj.weight"]
        hd = w.shape[1] // heads
        w[:, head * hd:(head + 1) * hd] *= scale
        applied.append(f"head L{layer}H{head} x{scale}")

    for item in plan.get("head_zero") or []:
        layer, head = int(item[0]), int(item[1])
        w = tensors[f"model.layers.{layer}.self_attn.o_proj.weight"]
        hd = w.shape[1] // heads
        w[:, head * hd:(head + 1) * hd] *= 0.0
        applied.append(f"head L{layer}H{head} ZEROED")

    for item in plan.get("layer_damp") or []:
        layer, a_s, m_s = int(item[0]), float(item[1]), float(item[2])
        if a_s != 1.0:
            tensors[f"model.layers.{layer}.self_attn.o_proj.weight"] *= a_s
            applied.append(f"layer {layer} attn x{a_s}")
        if m_s != 1.0:
            tensors[f"model.layers.{layer}.mlp.down_proj.weight"] *= m_s
            applied.append(f"layer {layer} mlp x{m_s}")

    lm_d = plan.get("lm_head_damp") or []
    if lm_d:
        if "lm_head.weight" in tensors:
            for tid, sc in lm_d:
                tensors["lm_head.weight"][int(tid)] *= float(sc)
                applied.append(f"lm_head row {tid} x{sc}")
        else:
            print("WARN: tied embeddings - skipping lm_head_damp "
                  "(would distort inputs too)", flush=True)

    if not applied:
        raise RuntimeError("edit plan applied nothing - refusing to continue")

    tmp = hf_dir / "model.edited.safetensors"
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, sp)
    del tensors
    gc.collect()
    print("applied edits:", "; ".join(applied), flush=True)
    return applied


def build_edited_gguf(cfg, plan, out):
    from huggingface_hub import snapshot_download

    hf = Path(snapshot_download(repo_id=cfg["model_hf"]))
    applied = apply_plan(hf, plan)
    jdump({"applied": applied, "plan": plan}, out / "edit_applied.json")

    build, bin_q = ensure_llamacpp()
    f16 = BUILD / "edited-f16.gguf"
    q4 = out / "edited-q4_k_m.gguf"
    if f16.exists():
        f16.unlink()
    subprocess.run(
        [sys.executable, str(build / "convert_hf_to_gguf.py"), str(hf),
         "--outfile", str(f16), "--outtype", "f16"],
        check=True)
    subprocess.run([str(bin_q), str(f16), str(q4), "Q4_K_M"], check=True)
    f16.unlink()  # free ~3 GB
    print(f"edited model ready: {q4}", flush=True)
    return str(q4)


def run_post(cfg, mine, trials, out):
    plan = cfg.get("edit_plan")
    if not plan:
        raise SystemExit("edit_plan is missing in .github/bench.yml")
    model_path = build_edited_gguf(cfg, plan, out)
    llm = make_llm(cfg, model_path)
    summary = run_trials(llm, cfg, mine, trials, "post", out)
    del llm
    gc.collect()
    return summary


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((ROOT / ".github" / "bench.yml").read_text())
    shards = int(cfg.get("shards", 5))
    trials = int(cfg.get("trials", 3))
    phase = cfg.get("phase", "baseline")
    rnd = int(cfg.get("round", 0))
    run_id = os.environ.get("GITHUB_RUN_ID", "local")

    out = ROOT / "ci-output" / f"bench_r{rnd}_s{args.shard}_{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")
    sys.stdout = Tee(sys.stdout, logf)
    sys.stderr = Tee(sys.stderr, logf)

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    exit_code = 0
    try:
        problems = jload(ROOT / "bench" / "problems.json")["problems"]
        mine = [p for i, p in enumerate(problems) if i % shards == args.shard]
        print(f"round={rnd} phase={phase} shard={args.shard}/{shards} "
              f"problems={[p['id'] for p in mine]} trials={trials}", flush=True)

        if phase == "baseline":
            run_baseline(cfg, mine, trials, out)
        elif phase == "post":
            run_post(cfg, mine, trials, out)
        else:
            raise SystemExit(f"unknown phase: {phase}")
    except BaseException:
        traceback.print_exc()
        exit_code = 1

    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    jdump({
        "round": rnd, "phase": phase, "shard": args.shard,
        "commit": os.environ.get("GITHUB_SHA", ""),
        "branch": os.environ.get("GITHUB_REF_NAME", ""),
        "run_url": (os.environ.get("GITHUB_SERVER_URL", "") + "/" +
                    os.environ.get("GITHUB_REPOSITORY", "") +
                    "/actions/runs/" + os.environ.get("GITHUB_RUN_ID", "")),
        "started_utc": started, "finished_utc": finished,
        "exit_code": exit_code,
    }, out / "meta.json")
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    logf.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
