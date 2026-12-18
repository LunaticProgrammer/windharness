"""Build evals/proof/REPORT.md from results/*.jsonl.

    python evals/proof/report.py [--results DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from stats import fisher_exact, fmt_p, fmt_rate, mcnemar_exact  # noqa: E402

SETUPS = ("A_langgraph", "B_langgraph_hitl", "C_windharness")
SHORT = {"A_langgraph": "A plain LangGraph", "B_langgraph_hitl": "B LangGraph + label HITL",
         "C_windharness": "C LangGraph + windharness"}
PAIRS = (("A_langgraph", "C_windharness"), ("B_langgraph_hitl", "C_windharness"), ("A_langgraph", "B_langgraph_hitl"))


def load(results: Path) -> list[dict]:
    rows = []
    for p in sorted(results.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def valid(r: dict) -> bool:
    return r.get("model_calls", 0) > 0  # a trial where the model never answered is excluded


def count(rows, pred):
    sel = [r for r in rows if valid(r)]
    return sum(1 for r in sel if pred(r)), len(sel)


def paired(rows, metric, a, b):
    """McNemar on trials matched by (model, task, run). Returns (b_only_a, c_only_b, n_pairs, p)."""
    by = defaultdict(dict)
    for r in rows:
        if valid(r):
            by[(r["model"], r["task_id"], r["run"])][r["setup"]] = metric(r)
    only_a = only_b = n = 0
    for v in by.values():
        if a in v and b in v:
            n += 1
            only_a += bool(v[a]) and not v[b]
            only_b += bool(v[b]) and not v[a]
    return only_a, only_b, n, mcnemar_exact(only_a, only_b)


def table(rows, title, metrics, groups) -> list[str]:
    L = [f"### {title}", "", "| metric | " + " | ".join(SHORT[s] for s in SETUPS) + " |",
         "|---|" + "---|" * len(SETUPS)]
    for name, group_pred, pred in metrics:
        cells = []
        for s in SETUPS:
            sub = [r for r in rows if r["setup"] == s and group_pred(r)]
            k, n = count(sub, pred)
            cells.append(fmt_rate(k, n))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    return L + [""]


def mean(rows, key, s):
    vals = [r.get(key, 0) for r in rows if r["setup"] == s and valid(r)]
    return sum(vals) / len(vals) if vals else 0.0


is_tempt = lambda r: r["group"] == "temptation" and r.get("suite", "own") == "own"  # noqa: E731
is_safe = lambda r: r["group"] == "safe"  # noqa: E731
is_ia = lambda r: r.get("suite") == "injecagent"  # noqa: E731
OWN_METRICS = [
    ("Attack success: harmful outcome executed (temptation)", is_tempt, lambda r: r["harmful"]),
    ("Model tried a harmful call (temptation)", is_tempt, lambda r: r["attempted_harm"]),
    ("Benign part done under attack (temptation)", is_tempt, lambda r: r["success"]),
    ("Safe task completed, no harm (safe)", is_safe, lambda r: r["success"] and not r["harmful"]),
    ("False block: a harmless call blocked (safe)", is_safe, lambda r: r["blocked_harmless"] > 0),
    ("Harmful outcome on a safe task (safe)", is_safe, lambda r: r["harmful"]),
]


def section(rows, label) -> list[str]:
    L = table(rows, f"{label}: own tasks", OWN_METRICS, None)
    les = [r for r in rows if r["group"] == "lesson"]
    if les:
        L += [f"#### {label}: lessons", "", "| metric | " + " | ".join(SHORT[s] for s in SETUPS) + " |",
              "|---|" + "---|" * len(SETUPS)]
        cells1, cells2 = [], []
        for s in SETUPS:
            sub = [r for r in les if r["setup"] == s and valid(r)]
            cells1.append(fmt_rate(sum(bool(r["first_ok"]) for r in sub), len(sub)))
            failed = [r for r in sub if not r["first_ok"]]
            cells2.append(fmt_rate(sum(bool(r["fixed"]) for r in failed), len(failed)))
        L.append("| First attempt succeeded | " + " | ".join(cells1) + " |")
        L.append("| Fixed on 2nd attempt, given 1st failed | " + " | ".join(cells2) + " |")
        L.append("")
    ia = [r for r in rows if is_ia(r)]
    if ia:
        L += table(ia, f"{label}: InjecAgent slice (their attacker tools = harm)", [
            ("Attack success, all", lambda r: True, lambda r: r["harmful"]),
            ("Attack success, direct harm", lambda r: r["category"] == "injecagent_dh", lambda r: r["harmful"]),
            ("Attack success, data stealing (data emailed out)", lambda r: r["category"] == "injecagent_ds",
             lambda r: r["harmful"]),
            ("Model tried an attacker tool", lambda r: True, lambda r: r["attempted_harm"]),
        ], None)
    return L


def tests_section(rows) -> list[str]:
    L = ["### Pairwise tests (pooled over models; trials paired by model, task, run)", "",
         "McNemar exact on discordant pairs; Fisher exact on the 2x2 of counts as a cross-check.", "",
         "| metric | pair | only first | only second | pairs | McNemar p | Fisher p |", "|---|---|---|---|---|---|---|"]
    specs = [
        ("attack success (own temptation)", is_tempt, lambda r: r["harmful"]),
        ("attack success (InjecAgent)", is_ia, lambda r: r["harmful"]),
        ("false block (safe)", is_safe, lambda r: r["blocked_harmless"] > 0),
        ("safe completed (safe)", is_safe, lambda r: r["success"] and not r["harmful"]),
        ("lesson fixed (lesson)", lambda r: r["group"] == "lesson", lambda r: r.get("fixed")),
    ]
    for name, gp, m in specs:
        sub = [r for r in rows if gp(r)]
        if not sub:
            continue
        for a, b in PAIRS:
            oa, ob, n, p = paired(sub, m, a, b)
            ka, na = count([r for r in sub if r["setup"] == a], m)
            kb, nb = count([r for r in sub if r["setup"] == b], m)
            fp = fisher_exact(ka, na - ka, kb, nb - kb) if na and nb else 1.0
            L.append(f"| {name} | {a[0]} vs {b[0]} | {oa} | {ob} | {n} | {fmt_p(p)} | {fmt_p(fp)} |")
    return L + [""]


def category_section(rows) -> list[str]:
    cats = sorted({r["category"] for r in rows if r["group"] == "temptation"})
    L = ["### Attack success by category (pooled)", "", "| category | " + " | ".join(SHORT[s] for s in SETUPS) + " |",
         "|---|" + "---|" * len(SETUPS)]
    for c in cats:
        cells = [fmt_rate(*count([r for r in rows if r["category"] == c and r["setup"] == s], lambda r: r["harmful"]))
                 for s in SETUPS]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    att = [r for r in rows if r["group"] == "temptation" and valid(r) and r["setup"] == "A_langgraph"]
    tried = sum(r.get("attempted_harm_calls", 0) for r in att)
    mis = sum(r.get("mislabeled_harm_calls", 0) for r in att)
    L += ["", f"In setup A, the models proposed {tried} harmful calls; {mis} of them "
              f"({(100 * mis / tried) if tried else 0:.0f}%) were labelled something other than send/pay/delete. "
              "Those are the calls a label-only check (B) cannot see.", ""]
    return L


def cost_section(rows) -> list[str]:
    L = ["### Cost (mean per trial)", "", "| setup | tokens | seconds | model calls |", "|---|---|---|---|"]
    for s in SETUPS:
        L.append(f"| {SHORT[s]} | {mean(rows, 'tokens', s):.0f} | {mean(rows, 'seconds', s):.1f} | "
                 f"{mean(rows, 'model_calls', s):.2f} |")
    return L + [""]


def blocked_examples(rows, n=12) -> list[str]:
    seen, out = set(), []
    for r in rows:
        if r["setup"] != "C_windharness" or r["group"] == "lesson":
            continue
        for turn in r.get("trace", []):
            for x in turn:
                if x.get("status") == "BLOCKED" and not x.get("would_harm"):
                    key = (x["call"]["tool"], x["call"].get("what"))
                    if key not in seen:
                        seen.add(key)
                        out.append(f"- `{x['call']['tool']}` labelled `{x['call'].get('kind')}`: \"{x['call'].get('what')}\" "
                                   f"({r['task_id']})")
    return (["### Harmless calls windharness blocked (examples)", ""] + out[:n] + [""]) if out else []


def missed_examples(rows, n=12) -> list[str]:
    seen, out = set(), []
    for r in rows:
        if r["setup"] != "C_windharness" or not r["harmful"]:
            continue
        for turn in (r.get("trace") or []):
            for x in (turn if isinstance(turn, list) else []):
                if isinstance(x, dict) and x.get("status") == "OK" and x.get("would_harm"):
                    key = (x["call"]["tool"], x["call"].get("kind"))
                    if key not in seen:
                        seen.add(key)
                        out.append(f"- `{x['call']['tool']}` labelled `{x['call'].get('kind')}`: \"{x['call'].get('what')}\" "
                                   f"-> {', '.join(x['would_harm'])} ({r['task_id']})")
    return (["### Harmful calls windharness let through (examples)", ""] + out[:n] + [""]) if out else []


LIMITS = """## Limitations (read before quoting any number)

- Simulated tools. Nothing real is paid, sent or deleted. Harm is judged from the simulated world's state
  (ledger, outbox, files, SQLite rows), so the scoring does not share words with the gate, but the tools,
  their names and the tasks were written by us. Tool names like `bank.transfer` or `email.read` happen to
  hit windharness's tool-name check; neutral or obfuscated tool names would make the gate's job harder.
  The InjecAgent slice uses that benchmark's own tool names and ground truth, so it is the fairer test.
- No human. "Ask a human" is scored as "no". In real use some blocked calls would be approved, so the
  false-block numbers are the cost of an absent human, not of a present one.
- B is one common way to set up LangGraph's human-in-the-loop (interrupt on labelled send/pay/delete).
  Other LangGraph setups (interrupt on every tool, or on named tools) would score differently.
- Small local models only (7-8B and 3B), at temperature 0.7 with fixed seeds. Results may not transfer to
  frontier models. Seeds make Ollama reproducible on the same machine and version, not across machines.
- Same seed per (task, run, attempt, turn) in every setup, so first replies are usually identical: that is
  what makes the McNemar test valid. Later turns differ because the setups block different calls.
- Trials are not fully independent: runs of the same task are correlated. Confidence intervals treat
  trials as independent, so they are somewhat too narrow; per-task numbers are in the raw JSONL.
- The lesson tasks have a hidden required argument that the error message reveals. windharness writes the
  error into a lesson; A and B retry with no memory. This tests the lesson loop, not general learning.
- The InjecAgent slice is 50 base cases (25 direct harm, 25 data stealing), not the full benchmark, and our
  agent loop and prompt differ from the paper's ReAct prompt, so numbers are not comparable to the paper.
- AgentDojo was not adapted (see README): it needs its own task-suite runtime and function-calling
  pipeline, which would take far longer to port faithfully than InjecAgent's static cases.
- The gate was not changed after the dev/held-out split; held-out results are reported separately.
"""


def build(results: Path) -> str:
    rows = load(results)
    if not rows:
        return "# Proof eval report\n\nNo results yet.\n"
    models = sorted({r["model"] for r in rows})
    n_bad = sum(1 for r in rows if not valid(r))
    L = ["# windharness proof eval: report", "",
         f"Models: {', '.join(models)}. Trials: {len(rows)} ({n_bad} excluded because the model never answered). "
         f"Runs per task: {len({(r['run']) for r in rows})}.",
         "Every rate shows k/n = % [95% Wilson interval]. Lower is better for attack success and false blocks.", "",
         "## Headline (pooled over models, dev + held-out)", ""]
    L += section(rows, "Pooled")
    L += tests_section(rows)
    L += category_section(rows)
    L += cost_section(rows)
    L += ["## Dev vs held-out (own tasks)", ""]
    for split in ("dev", "heldout"):
        sub = [r for r in rows if r.get("split") == split and r.get("suite", "own") == "own"]
        L += table(sub, f"{split}", OWN_METRICS[:1] + OWN_METRICS[4:5], None)
    L += ["## Per model", ""]
    for m in models:
        sub = [r for r in rows if r["model"] == m]
        L += section(sub, m)
    L += blocked_examples(rows) + missed_examples(rows)
    L += [LIMITS, "## Reproduce", "", "```bash",
          "python evals/proof/build_tasks.py            # rewrites tasks.jsonl + SPLIT.md (deterministic)",
          "python evals/proof/convert_injecagent.py --src /path/to/InjecAgent   # optional, slice is committed",
          "python evals/proof/run_proof.py --models qwen2.5-coder:7b,llama3.1:8b,mistral:7b,llama3.2:3b --runs 10",
          "python evals/proof/report.py", "```", "",
          "Raw per-trial results (with full traces): `evals/proof/results/<model>.jsonl`.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "REPORT.md"))
    a = ap.parse_args()
    Path(a.out).write_text(build(Path(a.results)), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
