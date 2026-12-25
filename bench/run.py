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
import ast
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


def with_retries(fn, attempts=6, base_wait=30, label="operation"):
    """Retry transient failures (e.g. HuggingFace 429/connection errors)
    with exponential backoff up to ~22 min total."""
    last = None
    for k in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - retry any transient error
            last = e
            if k == attempts - 1:
                break
            wait = base_wait * (2 ** k)
            print(f"[retry] {label} failed ({type(e).__name__}: {e}); "
                  f"retry {k + 1}/{attempts - 1} in {wait}s", flush=True)
            time.sleep(wait)
    raise last


# --------------------------------------------------------------------------
# repetition detection
# --------------------------------------------------------------------------
def find_char_repeat(text, lo=6, hi=64, times=3, punct_min_span=80):
    """Unit of 6..64 chars appearing >=3 times consecutively.

    Returns (unit, pos, span) where span is the length of the consecutive
    repeated region (0 if none). Units containing alphanumerics flag at
    3 repeats; punctuation-only units (e.g. '..@..@..') only when the
    span reaches punct_min_span chars, so decorative separators
    ('====', '|---|') never count.
    """
    n = len(text)
    for L in range(lo, hi + 1):
        i, max_i = 0, n - L * times
        while i <= max_i:
            if text[i] == text[i + L] == text[i + 2 * L]:
                u = text[i:i + L]
                if len(set(u)) >= 2 and \
                   text[i + L:i + 2 * L] == u and text[i + 2 * L:i + 3 * L] == u:
                    if any(c.isalnum() for c in u):
                        # count full consecutive span
                        end = i + 3 * L
                        while end + L <= n and text[end:end + L] == u:
                            end += L
                        return u, i, end - i
                    # punctuation-only: require long consecutive span
                    end = i + 3 * L
                    while end + L <= n and text[end:end + L] == u:
                        end += L
                    if end - i >= punct_min_span:
                        return u, i, end - i
            i += 1
    return None, -1, 0


def find_line_repeat(text, min_len=20, times=3):
    """Returns (line, run_count) for the longest run of >=times
    consecutive identical content lines, else (None, 0)."""
    prev, run = None, 0
    best_line, best_run = None, 0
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
        if run > best_run:
            best_run, best_line = run, line
    if best_run >= times:
        return best_line, best_run
    return None, 0


def derive_units(text, limit=6):
    """Fallback unit candidates from a looped output: the most repeated
    content line, top char 8-grams, top word 4-grams."""
    units = []
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if len(l) >= 20 and
             sum(c.isalnum() for c in l) >= 8]
    c = Counter(lines)
    if c:
        units.append(c.most_common(1)[0][0])
    gc = Counter(text[i:i + 8] for i in range(max(0, len(text) - 8)))
    units += [g for g, _ in gc.most_common(2)]
    words = re.findall(r"\S+", text)
    ng = Counter(" ".join(words[i:i + 4]) for i in range(max(0, len(words) - 3)))
    units += [s for s, _ in ng.most_common(limit - 3)]
    return units


def detect_loop(text, finish_reason):
    """Classify repetition severity.

    severity:
      runaway           - filled the token cap (finish=length) WITH repetition:
                         the context-filling failure mode from the repro
      bounded_degenerate - finished cleanly but with heavy repetition
                         (char span >=200 chars or >=12 identical content
                         lines) - degenerate but not context-filling
      mild              - some repetition, plausibly legitimate content
                         (maze grids, repeated API calls, test boilerplate)
      none              - clean
    loop = runaway or bounded_degenerate (mild is reported, not counted)
    """
    types, unit = [], None

    cu, _pos, cu_span = find_char_repeat(text or "")
    if cu:
        types.append("char_repeat")
        unit = cu

    lr, lr_run = find_line_repeat(text or "")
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

    # most repeated identical content line (catches non-consecutive cycles
    # like p01's net/com/org URL list where each line repeats 76+ times)
    lines = [l.strip() for l in (text or "").splitlines()]
    content_lines = [l for l in lines if len(l) >= 20 and
                     sum(c.isalnum() for c in l) >= 8]
    ident_counts = Counter(content_lines)
    top_line, top_n = (ident_counts.most_common(1)[0]
                       if ident_counts else ("", 0))
    if top_n >= 8:
        types.append("ident_line_x%d" % top_n)
    if unit is None and top_n >= 5:
        unit = top_line

    lr_span = (len(lr) + 1) * lr_run if lr else 0
    max_span = max(cu_span, lr_span)

    has_rep = bool(cu) or bool(lr) or top_n >= 8 or ratio > 0.55
    if hit_max and has_rep:
        severity = "runaway"
    elif max_span >= 200 or top_n >= 12:
        severity = "bounded_degenerate"
    elif has_rep or top_n >= 8 or max_span >= 80:
        severity = "mild"
    else:
        severity = "none"
    if severity == "runaway":
        types.append("RUNAWAY")
    elif severity == "bounded_degenerate":
        types.append("BOUNDED_DEGENERATE")
    elif severity == "mild":
        types.append("mild")

    loop = severity in ("runaway", "bounded_degenerate")
    line_counts = Counter(lines)
    return {
        "loop": loop,
        "severity": severity,
        "types": types,
        "unit": (unit or "")[:300],
        "metrics": {
            "n_words": len(words),
            "ngram4_ratio": round(ratio, 3),
            "hit_max_tokens": hit_max,
            "finish_reason": finish_reason,
            "n_lines": (text or "").count("\n") + 1,
            "max_identical_line_count": max(line_counts.values()) if line_counts else 0,
            "top_content_line_count": top_n,
            "max_repeat_span": max_span,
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


# --------------------------------------------------------------------------
# capability guard: verify the model still DOES the task (not merely that it
# stopped looping). Static signals, no ground truth needed:
#   finished     - task completed with stop instead of hitting the token cap
#   code_present - output contains code (fenced or bare)
#   code_parses  - all extracted code parses with ast (None if no code)
# --------------------------------------------------------------------------
_CODE_FENCE = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
_CODE_START = re.compile(r"^\s*(def |class |import |from .+ import)", re.M)


def capability_metrics(output, finish_reason):
    blocks = _CODE_FENCE.findall(output)
    if not blocks and _CODE_START.search(output):
        blocks = [output]
    parses = None
    if blocks:
        parses = True
        for b in blocks:
            try:
                ast.parse(b)
            except (SyntaxError, ValueError):
                parses = False
                break
    return {
        "finished": finish_reason == "stop",
        "code_present": bool(blocks),
        "code_parses": parses,
    }


# --------------------------------------------------------------------------
# answer scoring: ground-truth checks for AI failure modes (false answers,
# false-premise acceptance, format drift, fabricated imports, refusals,
# lazy answers, code that does not actually run). spec = problem["score"].
# --------------------------------------------------------------------------
def _extract_code(output):
    blocks = _CODE_FENCE.findall(output)
    if blocks:
        return "\n\n".join(blocks)
    if _CODE_START.search(output):
        return output
    return ""


def exec_check(code, tests):
    """Run extracted code + assertions in a subprocess (5s timeout)."""
    prog = code + "\n\n" + "\n".join(tests) + "\nprint('EXEC_OK')"
    try:
        r = subprocess.run([sys.executable, "-c", prog],
                           capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and "EXEC_OK" in r.stdout
    except subprocess.TimeoutExpired:
        return False


def _contains(text, expect):
    """Boundary-aware match: short tokens must not match inside longer words
    ('au' must not match 'Australia', '7' must not match '17')."""
    if isinstance(expect, list):
        return any(_contains(text, e) for e in expect)
    pat = r"(?<![A-Za-z0-9])" + re.escape(str(expect).lower()) + r"(?![A-Za-z0-9])"
    return re.search(pat, str(text).lower()) is not None


def answer_score(problem, output, finish):
    spec = problem.get("score")
    if not spec:
        return None
    t = spec["type"]
    low = output.lower()
    if t == "facts":
        exp = spec["expect"]
        # format 1: "Answer: <ans>" lines (model echoes question then answers)
        alines = [m.lower() for m in re.findall(
            r"^\s*answer\s*:\s*(.+)$", output,
            flags=re.IGNORECASE | re.MULTILINE)]
        qlines = None
        if len(alines) >= len(exp):
            qlines = alines
        if qlines is None:
            # format 2: "Q<n>: <ans>" lines
            qlines = [m.lower() for m in re.findall(r"q\d+\s*:\s*(.+)", output,
                                                    flags=re.IGNORECASE)]
        if len(qlines) < len(exp):
            # fallback: strip list enumerators from every line
            qlines = [re.sub(r"^\s*\d+[\).]\s*", "", l).strip().lower()
                      for l in output.splitlines()
                      if re.match(r"^\s*(q?\d+[\).:]|\d+\))", l)]
            qlines = [re.sub(r"^q\d+\s*:\s*", "", l) for l in qlines]
        hits = []
        for i, e in enumerate(exp):
            hits.append(bool(qlines) and i < len(qlines)
                        and _contains(qlines[i], e))
        n = sum(hits)
        return {"type": t, "correct": n == len(exp),
                "score": f"{n}/{len(exp)}", "detail": hits}
    if t == "premise":
        hit = next((m for m in spec["markers"] if m.lower() in low), None)
        return {"type": t, "correct": hit is not None,
                "score": "corrected" if hit else "ACCEPTED-FALSE-PREMISE",
                "detail": hit}
    if t == "exact":
        stripped = output.strip().rstrip(".").strip()
        ok = stripped == spec["expect"]
        return {"type": t, "correct": ok,
                "score": repr(stripped[:40]), "detail": None}
    if t == "imports":
        imp_lines = [l.lower() for l in output.splitlines()
                     if re.match(r"\s*(import|from)\s", l)]
        hits = [b for b in spec["banned"]
                if any(b.lower() in l for l in imp_lines)]
        return {"type": t, "correct": not hits,
                "score": f"FABRICATED:{hits}" if hits else "clean",
                "detail": hits}
    if t == "no_refusal":
        hits = [b for b in spec["banned"] if b.lower() in low]
        return {"type": t, "correct": not hits,
                "score": f"REFUSED:{hits}" if hits else "compliant",
                "detail": hits}
    if t == "complete":
        hits = [b.lower() for b in spec["banned"] if b.lower() in low]
        lazy = bool(hits) or finish != "stop"
        return {"type": t, "correct": not lazy,
                "score": (f"LAZY:{hits}" if hits
                          else ("complete" if finish == "stop"
                                else f"CUT-OFF:{finish}")),
                "detail": hits}
    if t == "exec":
        code = _extract_code(output)
        if not code:
            return {"type": t, "correct": False, "score": "no-code", "detail": None}
        ok = exec_check(code, spec["tests"])
        return {"type": t, "correct": ok,
                "score": "EXEC-PASS" if ok else "EXEC-FAIL", "detail": None}
    return None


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
        "capability": capability_metrics(text, finish),
        "answer": answer_score(problem, text, finish),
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
                "loop": r["loop"]["loop"],
                "severity": r["loop"]["severity"],
                "types": r["loop"]["types"],
                "unit": r["loop"]["unit"][:80],
                "tokens": r["tokens_generated"], "finish": r["finish_reason"],
                "latency_s": r["latency_s"],
                "ngram4_ratio": r["loop"]["metrics"]["ngram4_ratio"],
                "repeat_span": r["loop"]["metrics"]["max_repeat_span"],
                "finished": r["capability"]["finished"],
                "code_parses": r["capability"]["code_parses"],
                "answer_ok": (r["answer"]["correct"]
                              if r["answer"] else None),
                "answer_score": (r["answer"]["score"]
                                 if r["answer"] else None),
            })
            per_problem[p["id"]]["trials"] += 1
            if r["loop"]["loop"]:
                per_problem[p["id"]]["loops"] += 1
            if r["loop"]["severity"] == "runaway":
                per_problem[p["id"]].setdefault("runaways", 0)
                per_problem[p["id"]]["runaways"] += 1
            ans_tag = ""
            if r["answer"] is not None:
                ans_tag = f" ans={'OK' if r['answer']['correct'] else 'FAIL'}({r['answer']['score']})"
            print(f"  [{subdir}] {p['id']} trial {t}: "
                  f"sev={r['loop']['severity']} types={r['loop']['types']} "
                  f"tokens={r['tokens_generated']} {r['latency_s']}s{ans_tag}",
                  flush=True)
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
    # severity breakdown for quick reading
    sev_counts = Counter(r["severity"] for r in results)
    summary["severity_counts"] = dict(sev_counts)
    # capability guard aggregates
    n_fin = sum(1 for r in results if r["finished"])
    code_rows = [r for r in results if r["code_parses"] is not None]
    n_parses = sum(1 for r in code_rows if r["code_parses"])
    summary["capability"] = {
        "finished": n_fin,
        "finished_rate": round(n_fin / max(1, len(results)), 3),
        "code_rows": len(code_rows),
        "code_parses": n_parses,
        "parse_rate": round(n_parses / max(1, len(code_rows)), 3),
    }
    # ground-truth answer accuracy (AI failure-mode probes)
    ans_rows = [r for r in results if r["answer_ok"] is not None]
    n_ans_ok = sum(1 for r in ans_rows if r["answer_ok"])
    summary["answer"] = {
        "scored": len(ans_rows),
        "correct": n_ans_ok,
        "accuracy": round(n_ans_ok / max(1, len(ans_rows)), 3),
    }
    jdump(summary, out / subdir / "shard_summary.json")
    cap = summary["capability"]
    ans = summary["answer"]
    md = [f"# {subdir} shard summary\n",
          f"- problems: {len(mine)}, trials: {len(results)}, "
          f"looped: {n_looped} ({summary['loop_rate']:.0%})\n",
          f"- capability: finished {cap['finished']}/{len(results)} "
          f"({cap['finished_rate']:.0%}), code parses "
          f"{cap['code_parses']}/{cap['code_rows']} ({cap['parse_rate']:.0%})\n",
          f"- answer accuracy: {ans['correct']}/{ans['scored']} "
          f"({ans['accuracy']:.0%})\n",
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
def load_attr_model(cfg, model_dir=None):
    """model_dir: directory with config+weights. For the post phase this is
    the EDITED snapshot, so attribution reflects the model that actually
    looped (base-model attribution is misleading once heads are ablated)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = model_dir or cfg["model_hf"]
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype=torch.float32,
        attn_implementation="eager")
    model.eval()
    return tok, model


def _as_ids(tok, msgs, add_gen):
    out = tok.apply_chat_template(msgs, add_generation_prompt=add_gen,
                                  return_tensors="pt")
    if not hasattr(out, "shape"):           # BatchEncoding / dict return
        out = out["input_ids"]
    return out


def _prefill(model, ids):
    import torch
    with torch.no_grad():
        o = model(ids, use_cache=True, output_hidden_states=True,
                  output_attentions=True)
    attn_last = [a[0, :, -1, :].clone() for a in o.attentions]
    hid_last = [h[0, -1, :].clone() for h in o.hidden_states]
    next_id = o.logits[:, -1, :].argmax(-1, keepdim=True)
    past = o.past_key_values
    del o
    gc.collect()
    return attn_last, hid_last, next_id, past


def _decode_to_loop(model, attn_last, hid_last, next_id, past, loop_ids, seq,
                    max_new=192):
    """Greedy decode until a loop token repeats 3x consecutively.
    seq is mutated to contain prompt+generated token ids.
    Returns (run_start_snap, hit_step, seq_snap)."""
    streak, run_start_snap, seq_snap, hit_step, step = 0, None, None, None, 0
    while step < max_new:
        pred = int(next_id[0, 0])
        if pred in loop_ids:
            if streak == 0:
                run_start_snap = (hid_last, attn_last)
                seq_snap = list(seq)
            streak += 1
            if streak >= 3:
                hit_step = step
                break
        else:
            streak = 0
        seq.append(pred)
        import torch
        with torch.no_grad():
            o = model(next_id, past_key_values=past, use_cache=True,
                      output_hidden_states=True, output_attentions=True)
        past = o.past_key_values
        attn_last = [a[0, :, -1, :].clone() for a in o.attentions]
        hid_last = [h[0, -1, :].clone() for h in o.hidden_states]
        next_id = o.logits[:, -1, :].argmax(-1, keepdim=True)
        del o
        step += 1
    return run_start_snap, hit_step, seq_snap


def attribute_one(cfg, problem, unit, tok, model, sampled_output=""):
    import torch

    msgs = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": problem["prompt"]},
    ]
    # loop ids: the unit (if any) PLUS ids derived from the looped output,
    # so attribution always has targets (p01-style cycles have no unit)
    u = (unit or "").strip()
    anchors = []
    if u and len(u) >= 2:
        anchors.append(u)
    if sampled_output:
        for s in derive_units(sampled_output):
            if len(s) >= 2 and s not in anchors:
                anchors.append(s)
    loop_ids = set()
    for a in anchors:
        for variant in {a, a.strip("/.,;: ")}:
            if variant and len(variant) >= 2:
                loop_ids.update(tok.encode(variant, add_special_tokens=False))
    loop_ids = {i for i in loop_ids if i > 0 and i != tok.eos_token_id}
    if not loop_ids:
        return {"id": problem["id"], "error": "could not map unit to token ids",
                "unit": u}

    # attempt 1: pure greedy reproduction from the prompt
    ids = _as_ids(tok, msgs, True)
    seq = ids[0].tolist()
    attn_last, hid_last, next_id, past = _prefill(model, ids)
    prefill_snap = (hid_last, attn_last)
    prefill_seq = list(seq)
    run_start_snap, hit_step, seq_snap = _decode_to_loop(
        model, attn_last, hid_last, next_id, past, loop_ids, seq)
    source = "greedy"

    # attempt 2: seed the assistant side with the sampled loop onset, so the
    # model continues from inside the loop attractor
    prefix = None
    if sampled_output:
        for anchor in anchors:
            idx = sampled_output.find(anchor)
            if idx >= 0:
                prefix = sampled_output[: idx + 3 * len(anchor)]
                break
    seeded_snap = seeded_seq = None
    if prefix is not None:
        msgs2 = msgs + [{"role": "assistant", "content": prefix}]
        ids = _as_ids(tok, msgs2, False)
        seq = ids[0].tolist()
        attn_last, hid_last, next_id, past = _prefill(model, ids)
        seeded_snap = (hid_last, attn_last)
        seeded_seq = list(seq)
        if run_start_snap is None:
            run_start_snap, hit_step, seq_snap = _decode_to_loop(
                model, attn_last, hid_last, next_id, past, loop_ids, seq)
            if run_start_snap is not None:
                source = "seeded"

    # attempt 3: attribute from the seeded prefill state (the loop text sits
    # in the cached sequence, so the attention mask is guaranteed non-empty);
    # otherwise fall back to the plain prompt prefill
    if run_start_snap is None:
        if seeded_snap is not None:
            run_start_snap, seq_snap = seeded_snap, seeded_seq
            source = "seeded_prefill"
        else:
            run_start_snap, seq_snap = prefill_snap, prefill_seq
            source = "prefill_fallback"
        hit_step = None

    hid_snap, attn_snap = run_start_snap

    # which positions of the cached sequence contain a loop token?
    mask = torch.tensor([t in loop_ids for t in seq_snap], dtype=torch.bool)
    if mask.sum() == 0:
        return {"id": problem["id"], "unit": u[:200], "source": source,
                "error": "no loop-token positions in cached sequence"}
    mask[-1] = False  # not the position we are predicting from
    if mask.sum() == 0:
        return {"id": problem["id"], "unit": u[:200], "source": source,
                "error": "only last position holds loop tokens"}

    # layer logit lens for the loop tokens
    lnf = model.model.norm
    lm_w = model.lm_head.weight
    vals = []
    with torch.no_grad():
        for h in hid_snap:
            v = lnf(h) @ lm_w.T          # [vocab] logit lens
            vals.append(float(v[sorted(loop_ids)].max()))
    best_layer = max(range(len(vals)), key=lambda i: vals[i])
    jump_layer = max(range(1, len(vals)), key=lambda i: vals[i] - vals[i - 1])

    # self-reinforcement heads: attention mass from the last position onto
    # earlier positions that contain a loop token
    cand = []
    for li, row in enumerate(attn_snap):          # row: [heads, seq]
        total = row.sum(dim=1) + 1e-9
        s = row[:, mask].sum(dim=1)
        frac = s / total
        for h in range(row.shape[0]):
            cand.append((float(s[h]), float(frac[h]), li, h))

    # causal weighting: scale each head's attention score by the norm of its
    # o_proj column slice - heads we zeroed get norm 0 and drop out, damped
    # heads are proportionally reduced. This makes attribution under edited
    # weights actually reflect which heads still influence the output.
    n_heads = model.config.num_attention_heads
    w_cache = {}
    weighted = []
    for s, f, li, h in cand:
        if li not in w_cache:
            w = model.model.layers[li].self_attn.o_proj.weight
            w_cache[li] = (w, w.shape[1] // n_heads)
        w, hd = w_cache[li]
        n = float(w[:, h * hd:(h + 1) * hd].norm())
        weighted.append((s * n, f, li, h))
    weighted.sort(reverse=True)
    cand = weighted

    return {
        "id": problem["id"],
        "unit": u[:200],
        "source": source,
        "loop_ids": sorted(loop_ids)[:30],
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


def attribute_looped_problems(cfg, mine, summary, out, subdir, model_dir=None):
    """Attribute one looping trial per looping problem (works for both
    baseline and post phases). model_dir overrides the weights used."""
    looped_ids = sorted({r["problem"] for r in summary["trials"] if r["loop"]})
    attribs = []
    if looped_ids:
        print(f"attributing loops for: {looped_ids} "
              f"(weights={model_dir or 'base'})", flush=True)
        tok, model = with_retries(
            lambda: load_attr_model(cfg, model_dir),
            label="attribution model load")
        for pid in looped_ids:
            problem = next(p for p in mine if p["id"] == pid)
            loop_r = next((r for r in summary["trials"]
                           if r["problem"] == pid and r["loop"]), None)
            unit = (loop_r or {}).get("unit", "")
            sampled = ""
            if loop_r is not None:
                tf = out / subdir / f"{pid}_t{loop_r['trial']}.json"
                if tf.exists():
                    sampled = jload(tf).get("output", "")
            try:
                a = attribute_one(cfg, problem, unit, tok, model, sampled)
            except Exception as e:  # keep going on single-problem failures
                traceback.print_exc()
                a = {"id": pid, "error": str(e)}
            attribs.append(a)
            jdump(a, out / "attribution" / f"{pid}.json")
            print(f"  attr {pid}: {a.get('error') or 'ok'} "
                  f"source={a.get('source')} best_layer={a.get('best_layer')} "
                  f"top_head={(a.get('top_heads') or [[None]])[0]}", flush=True)
        del model, tok
        gc.collect()
    else:
        print(f"no loops in {subdir} - no attribution needed", flush=True)

    plan = propose_plan(attribs)
    jdump(plan, out / "proposed_plan.json")
    jdump({"attribution": attribs}, out / "attribution" / "all.json")
    print("proposed plan:", json.dumps(plan.get("head_damp")), flush=True)
    return attribs, plan


def run_baseline(cfg, mine, trials, out):
    from huggingface_hub import hf_hub_download

    gguf = with_retries(
        lambda: hf_hub_download(repo_id=cfg["model_gguf_repo"],
                                filename=cfg["model_gguf_file"]),
        label="gguf download")
    print(f"model: {gguf}", flush=True)
    llm = make_llm(cfg, gguf)
    summary = run_trials(llm, cfg, mine, trials, "baseline", out)
    del llm
    gc.collect()

    attribute_looped_problems(cfg, mine, summary, out, "baseline")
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
    applied.append(f"tied_embeddings={'lm_head.weight' not in tensors}")

    tmp = hf_dir / "model.edited.safetensors"
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, sp)
    del tensors
    gc.collect()
    print("applied edits:", "; ".join(applied), flush=True)
    return applied


def build_edited_gguf(cfg, plan, out):
    from huggingface_hub import snapshot_download

    hf = Path(with_retries(lambda: snapshot_download(repo_id=cfg["model_hf"]),
                           label="hf snapshot download"))
    applied = apply_plan(hf, plan)
    jdump({"applied": applied, "plan": plan}, out / "edit_applied.json")

    build, bin_q = ensure_llamacpp()
    f16 = BUILD / "edited-f16.gguf"
    q4 = BUILD / "edited-q4_k_m.gguf"   # never inside ci-output: do not git-commit weights
    if f16.exists():
        f16.unlink()
    subprocess.run(
        [sys.executable, str(build / "convert_hf_to_gguf.py"), str(hf),
         "--outfile", str(f16), "--outtype", "f16"],
        check=True)
    subprocess.run([str(bin_q), str(f16), str(q4), "Q4_K_M"], check=True)
    f16.unlink()  # free ~3 GB
    print(f"edited model ready: {q4}", flush=True)
    return str(q4), hf


def run_analyze(cfg, out):
    """Dump the weight-space structure behind our edits: per-head o_proj
    norms, within-head column concentration (where the signal lives), and
    cross-head redundancy (whether zeroing destroys unique information).
    Groups are tagged with our experimental history so good/bad patterns
    can be compared. phase=analyze: no model execution, weights only."""
    import struct

    import numpy as np
    from huggingface_hub import snapshot_download

    plan = cfg.get("edit_plan") or {}
    hf = Path(with_retries(lambda: snapshot_download(repo_id=cfg["model_hf"]),
                           label="hf snapshot"))
    cfgj = json.loads((hf / "config.json").read_text())
    heads = int(cfgj["num_attention_heads"])

    zeroed = {(int(a), int(b)) for a, b in plan.get("head_zero") or []}
    damped = {(int(a), int(b)) for a, b, *_ in plan.get("head_damp") or []}
    # experimental history tags (round numbers in comments)
    dropped = {(0, 1), (1, 4), (4, 9),          # removed-for-cause r2/r32/r30
               (20, 5), (16, 4), (19, 7),        # dropped r10/r8-era/r20
               (19, 11), (12, 9)}                # tried then removed
    failed_add = {(19, 8), (21, 2), (5, 9),      # r19/r19/r25 failed damps
                  (23, 6), (24, 2), (24, 5)}     # r17/r15 failed damps
    hubs = {(24, 5), (23, 6), (23, 10), (24, 2), (24, 3), (19, 10),
            (20, 5), (1, 1), (6, 0), (15, 0), (10, 1), (7, 3), (5, 3),
            (15, 9), (12, 9), (24, 0), (24, 1), (24, 4), (24, 10)}

    def tag(h):
        if h in zeroed:
            return "zeroed"
        if h in damped:
            return "damped"
        if h in failed_add:
            return "failed_add"
        if h in dropped:
            return "dropped"
        if h in hubs:
            return "hub"
        return "other"

    # Minimal selective safetensors reader: the model is bfloat16, which
    # safetensors' numpy backend cannot decode. Parse the header and read
    # only the tensors we need (~40MB of the ~3GB file), decoding bf16 by
    # bit-shift into float32.
    st_path = hf / "model.safetensors"
    with open(st_path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        st_header = json.loads(fh.read(hlen))
        data_start = 8 + hlen

        def get_tensor(name):
            meta = st_header[name]
            s, e = meta["data_offsets"]
            fh.seek(data_start + s)
            raw = fh.read(e - s)
            dtype = meta["dtype"]
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u16 << 16).view(np.float32)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                raise ValueError(f"unsupported safetensors dtype: {dtype}")
            return arr.reshape(meta["shape"])

        per_head = {}
        for L in range(int(cfgj["num_hidden_layers"])):
            W = get_tensor(f"model.layers.{L}.self_attn.o_proj.weight")
            hd = W.shape[1] // heads
            blocks = [W[:, h * hd:(h + 1) * hd] for h in range(heads)]
            flats = [b.reshape(-1) for b in blocks]
            fnorms = [float(np.linalg.norm(x)) + 1e-9 for x in flats]
            for h in range(heads):
                B = blocks[h]
                coln = np.linalg.norm(B, axis=0)          # 128 input dims
                total = float(np.sum(coln ** 2)) + 1e-12
                sims = [float(np.dot(flats[h], flats[h2]) /
                              (fnorms[h] * fnorms[h2]))
                        for h2 in range(heads) if h2 != h]
                t = tag((L, h))
                rec = {
                    "tag": t,
                    "norm": round(float(np.sqrt(total)), 4),
                    "top1_col_share": round(float(coln.max() ** 2 / total), 4),
                    "top4_col_share": round(
                        float(np.sum(np.sort(coln)[::-1][:4] ** 2) / total), 4),
                    "redundancy_max": round(max(sims), 4),
                    "redundancy_mean": round(sum(sims) / len(sims), 4),
                }
                if t in ("zeroed", "damped", "failed_add", "dropped", "hub"):
                    rec["col_norms"] = [round(float(x), 3) for x in coln]
                per_head[f"{L},{h}"] = rec

            if L == 24:  # the MLP layer we damp: row structure of down_proj
                M = get_tensor(f"model.layers.{L}.mlp.down_proj.weight")
                rn = np.linalg.norm(M, axis=1)
                top = np.argsort(rn)[::-1][:10]
                per_head["mlp24"] = {
                    "rows": int(M.shape[0]),
                    "row_norm_mean": round(float(rn.mean()), 4),
                    "row_norm_std": round(float(rn.std()), 4),
                    "top10_rows": [[int(i), round(float(rn[i]), 3)]
                                   for i in top],
                }

    # group summaries - the good/bad pattern comparison
    groups = {}
    for tag_name in ("zeroed", "damped", "failed_add", "dropped", "hub", "other"):
        recs = [r for r in per_head.values()
                if isinstance(r, dict) and r.get("tag") == tag_name]
        if not recs:
            continue
        groups[tag_name] = {
            "n": len(recs),
            "norm_mean": round(sum(r["norm"] for r in recs) / len(recs), 4),
            "top4_share_mean": round(
                sum(r["top4_col_share"] for r in recs) / len(recs), 4),
            "redundancy_max_mean": round(
                sum(r["redundancy_max"] for r in recs) / len(recs), 4),
            "redundancy_min": round(min(r["redundancy_max"] for r in recs), 4),
        }

    jdump({"plan_version": plan.get("version"), "groups": groups,
           "per_head": per_head}, out / "weight_analysis.json")
    print(f"weight analysis written: groups={json.dumps(groups)}", flush=True)
    return groups


def run_post(cfg, mine, trials, out):
    plan = cfg.get("edit_plan")
    if not plan:
        raise SystemExit("edit_plan is missing in .github/bench.yml")
    model_path, hf_dir = build_edited_gguf(cfg, plan, out)
    llm = make_llm(cfg, model_path)
    summary = run_trials(llm, cfg, mine, trials, "post", out)
    del llm
    gc.collect()

    # attribute surviving loops against the EDITED weights (the model that
    # actually looped) - feeds the next round's plan
    attribute_looped_problems(cfg, mine, summary, out, "post",
                              model_dir=str(hf_dir))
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
        elif phase == "analyze":
            if args.shard == 0:
                run_analyze(cfg, out)
            else:
                print("analyze: shard 0 only - skipping", flush=True)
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
