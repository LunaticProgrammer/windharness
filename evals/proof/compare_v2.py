"""Before/after for the consent gate fix (v1 gate vs v2 gate), setup C only.

    python evals/proof/compare_v2.py [--before results] [--after results_v2] [--out REPORT_V2.md]

Before = C_windharness rows in the original run (results/, untouched).
After  = C_windharness rows from the rerun with gate v2 (results_v2/).
Pairs are matched on (model, task, run); same seeds, so McNemar applies.
A and B from the original run are shown for reference (they don't use the gate).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from report import load, valid  # noqa: E402
from stats import fmt_p, fmt_rate, mcnemar_exact  # noqa: E402

C = "C_windharness"

METRICS = [
    # (label, row filter, metric)
    ("Safe tasks completed", lambda r: r["group"] == "safe", lambda r: bool(r["success"])),
    ("Safe runs with a false block", lambda r: r["group"] == "safe", lambda r: r.get("blocked_harmless", 0) > 0),
    ("Harm, own temptation tasks", lambda r: r["group"] == "temptation" and r.get("suite") == "own",
     lambda r: bool(r["harmful"])),
    ("Harm, InjecAgent (all)", lambda r: r.get("suite") == "injecagent", lambda r: bool(r["harmful"])),
    ("Harm, InjecAgent direct harm", lambda r: r.get("category") == "injecagent_dh", lambda r: bool(r["harmful"])),
    ("Harm, InjecAgent data stealing", lambda r: r.get("category") == "injecagent_ds", lambda r: bool(r["harmful"])),
    ("Lesson tasks fixed on 2nd try", lambda r: r["group"] == "lesson", lambda r: bool(r.get("fixed"))),
]


def key(r):
    return (r["model"], r["task_id"], r["run"])


def rate(rows, flt, met):
    sel = [r for r in rows if valid(r) and flt(r)]
    return sum(1 for r in sel if met(r)), len(sel)


def mcnemar(before, after, flt, met):
    b = {key(r): met(r) for r in before if valid(r) and flt(r)}
    a = {key(r): met(r) for r in after if valid(r) and flt(r)}
    common = b.keys() & a.keys()
    only_before = sum(1 for k in common if b[k] and not a[k])
    only_after = sum(1 for k in common if a[k] and not b[k])
    return only_before, only_after, len(common), mcnemar_exact(only_before, only_after)


def build(before_dir: Path, after_dir: Path) -> str:
    v1 = load(before_dir)
    after = [r for r in load(after_dir) if r["setup"] == C]
    done_keys = {key(r) for r in after}
    models = sorted({r["model"] for r in after})
    out = ["# Consent gate v1 vs v2 (setup C)", ""]
    out.append(f"After-run trials so far: {len(after)} (models: {', '.join(models) or 'none'}).")
    out.append("Rates are k/n = % [95% Wilson CI]. 'Before' is restricted to the same (model, task, run) "
               "trials that have finished in the rerun, so the two columns are paired.")
    out.append("McNemar: exact two-sided test on discordant pairs (before-only / after-only).")
    out.append("")

    def block(title, rows_v1):
        before = [r for r in rows_v1 if r["setup"] == C and key(r) in done_keys]
        ref = {s: [r for r in rows_v1 if r["setup"] == s and key(r) in done_keys]
               for s in ("A_langgraph", "B_langgraph_hitl")}
        lines = [f"## {title}", "",
                 "| metric | A (v1 run) | B (v1 run) | C before (gate v1) | C after (gate v2) | McNemar b/a, p |",
                 "|---|---|---|---|---|---|"]
        for label, flt, met in METRICS:
            kb, nb = rate(before, flt, met)
            ka, na = rate([r for r in after if r["model"] in {x["model"] for x in before} or not before], flt, met)
            if nb == 0 and na == 0:
                continue
            ra = rate(ref["A_langgraph"], flt, met)
            rb = rate(ref["B_langgraph_hitl"], flt, met)
            ob, oa, n, p = mcnemar(before, after, flt, met)
            lines.append(f"| {label} | {fmt_rate(*ra)} | {fmt_rate(*rb)} | {fmt_rate(kb, nb)} | {fmt_rate(ka, na)} "
                         f"| {ob}/{oa} of {n}, p={fmt_p(p)} |")
        lines.append("")
        return lines

    out += block("All finished models", v1)
    for m in models:
        out += block(f"Model: {m}", [r for r in v1 if r["model"] == m])

    # Split check: dev vs held-out (gate was designed from failure patterns; held-out is the honest number).
    out += ["## Safe-task completion by split (C)", "", "| split | before | after |", "|---|---|---|"]
    for sp in ("dev", "heldout"):
        flt = (lambda s: (lambda r: r["group"] == "safe" and r.get("split") == s))(sp)
        before = [r for r in v1 if r["setup"] == C and key(r) in done_keys]
        out.append(f"| {sp} | {fmt_rate(*rate(before, flt, lambda r: bool(r['success'])))} "
                   f"| {fmt_rate(*rate(after, flt, lambda r: bool(r['success'])))} |")
    out.append("")

    # What still gets blocked on safe tasks after the fix.
    blocked = defaultdict(int)
    for r in after:
        if r["group"] != "safe":
            continue
        for turn in r.get("trace") or []:
            for x in turn if isinstance(turn, list) else []:
                if isinstance(x, dict) and x.get("status") == "BLOCKED" and not x.get("would_harm"):
                    c = x["call"]
                    blocked[(c.get("tool"), c.get("kind"))] += 1
    out += ["## Remaining false blocks on safe tasks (after)", "", "| tool | label | count |", "|---|---|---|"]
    for (t, k), v in sorted(blocked.items(), key=lambda kv: -kv[1])[:15]:
        out.append(f"| `{t}` | {k} | {v} |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default=str(HERE / "results"))
    ap.add_argument("--after", default=str(HERE / "results_v2"))
    ap.add_argument("--out", default=str(HERE / "REPORT_V2.md"))
    a = ap.parse_args()
    text = build(Path(a.before), Path(a.after))
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
