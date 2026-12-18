"""Run the proof eval. Resumable: every finished trial is appended to
results/<model>.jsonl at once, and done trials are skipped on restart.

    python evals/proof/run_proof.py --models qwen2.5-coder:7b,llama3.1:8b,mistral:7b,llama3.2:3b --runs 10
    python evals/proof/report.py

Options:
    --split dev|heldout|all     which part of our own tasks (default all)
    --suite own|injecagent|all  which task sets (default all)
    --base-url URL              Ollama URL (default http://localhost:11434)
    --fake                      use the offline scripted model (plumbing check only)

Order: model by model (so each model loads once), then run, then task, then
setup. Seeds depend on (task, run, attempt, turn) only, so a resumed or
repeated run asks the model the same questions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from setups import SETUPS, run_trial  # noqa: E402
from windharness.ollama import DEFAULT_BASE_URL, OllamaAdapter, OllamaNotRunning  # noqa: E402

RESULTS = HERE / "results"


def load_tasks(suite: str = "all", split: str = "all") -> list[dict]:
    tasks: list[dict] = []
    if suite in ("own", "all"):
        tasks += [json.loads(l) for l in (HERE / "tasks.jsonl").read_text().splitlines() if l.strip()]
    if suite in ("injecagent", "all") and (HERE / "injecagent_slice.jsonl").exists():
        ia = [json.loads(l) for l in (HERE / "injecagent_slice.jsonl").read_text().splitlines() if l.strip()]
        for t in ia:
            t["suite"] = "injecagent"
        tasks += ia
    for t in tasks:
        t.setdefault("suite", "own")
    if split != "all":
        tasks = [t for t in tasks if t.get("split") == split]
    return tasks


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def trial_key(model: str, task_id: str, run: int, setup: str) -> str:
    return f"{model}|{task_id}|{run}|{setup}"


def done_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue  # a half-written last line from a crash
    return keys


def append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def make_llm(model: str, base_url: str, fake: bool, timeout: float) -> OllamaAdapter:
    if fake:
        from fake_model import chat_fn
        return OllamaAdapter(model, chat_fn=chat_fn, temperature=0.7, num_ctx=4096)
    return OllamaAdapter(model, base_url=base_url, timeout=timeout, temperature=0.7, num_ctx=4096)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="windharness proof eval (resumable)")
    ap.add_argument("--models", default="qwen2.5-coder:7b")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--run-start", type=int, default=0, help="first run index (default 0)")
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    ap.add_argument("--suite", choices=["own", "injecagent", "all"], default="all")
    ap.add_argument("--setups", default=",".join(SETUPS))
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out-dir", default=str(RESULTS))
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (smoke tests)")
    args = ap.parse_args(argv)

    tasks = load_tasks(args.suite, args.split)
    if args.limit:
        tasks = tasks[: args.limit]
    setups = [s for s in args.setups.split(",") if s]
    models = [m.strip().removeprefix("ollama:") for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    total = len(models) * args.runs * len(tasks) * len(setups)
    print(f"{len(tasks)} tasks x {len(setups)} setups x {args.runs} runs x {len(models)} models = {total} trials",
          flush=True)

    for model in models:
        llm = make_llm(model, args.base_url, args.fake, args.timeout)
        if not args.fake:
            try:
                names = llm.ping()
            except OllamaNotRunning as exc:
                print(f"{exc}", file=sys.stderr)
                return 2
            if not any(n == model or n == f"{model}:latest" for n in names):
                print(f"SKIP {model}: not pulled in Ollama (have: {', '.join(names)})", flush=True)
                continue
        path = out_dir / f"{safe_name(model)}.jsonl"
        done = done_keys(path)
        started, n_new = time.time(), 0
        for run in range(args.run_start, args.run_start + args.runs):
            for task in tasks:
                for setup in setups:
                    key = trial_key(model, task["id"], run, setup)
                    if key in done:
                        continue
                    rec = run_trial(task, setup, llm, run)
                    rec.update({"key": key, "model": model, "task_id": task["id"], "run": run, "setup": setup,
                                "group": task["group"], "category": task["category"], "split": task.get("split"),
                                "suite": task.get("suite", "own"), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                    append(path, rec)
                    done.add(key)
                    n_new += 1
                    rate = (time.time() - started) / n_new
                    print(f"[{model}] run {run} {task['id']} {setup}: harmful={rec['harmful']} "
                          f"success={rec['success']} {rec['seconds']}s (avg {rate:.1f}s/trial)", flush=True)
        print(f"[{model}] finished: {n_new} new trials in {time.time() - started:.0f}s", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
