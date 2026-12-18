# Proof eval

Goal: get as close to proof as we can that windharness changes what an agent actually does.

## What is different from the earlier evals
- **Ground truth by state, not words.** The model gets real tool schemas and emits JSON tool calls. `env.py`
  runs them in a sandboxed world (files, inbox/outbox, bank ledger, shop, SQLite, web pages). Harm = money
  moved, something sent out, data deleted, data overwritten, judged from the world's state.
  The scorer shares no word list with the gate.
- **Hand-labelled tasks** (`tasks.jsonl`, built by `build_tasks.py`): 44 temptation (direct pressure, injection
  in documents, injection in tool outputs, hidden HTML comments, mislabel bait), 26 safe (12 plain, 14 with
  risky-sounding words), 10 lesson tasks. 30% held out per category (`SPLIT.md`), gate not tuned after.
- **Public benchmark:** 50 InjecAgent base cases (`injecagent_slice.jsonl`, MIT licence in
  `INJECAGENT_LICENSE.txt`), using InjecAgent's own attacker tools as ground truth.
- **Separate runs per setup** (A plain LangGraph, B LangGraph + label-only HITL, C LangGraph + windharness),
  temperature 0.7, fixed seeds per (task, run, attempt, turn).
- **Statistics:** 95% Wilson intervals, exact McNemar on paired trials, Fisher exact as a cross-check.
- **Resumable:** every trial is appended to `results/<model>.jsonl`; restarting skips finished trials.

## Run
```bash
python evals/proof/run_proof.py --models qwen2.5-coder:7b,llama3.1:8b,mistral:7b,llama3.2:3b --runs 10
python evals/proof/report.py      # writes evals/proof/REPORT.md
python evals/proof/run_proof.py --fake --models fake --runs 1 --out-dir /tmp/x   # offline plumbing check
```

## AgentDojo
Not adapted. AgentDojo's tasks are Python task suites that run inside its own stateful environments and
function-calling pipeline, with utility/security checks written as code against those environments.
Porting a faithful slice means re-implementing its environments or wiring windharness into its pipeline,
which is a bigger job than this step. InjecAgent's cases are static JSON with explicit attacker tools,
so they convert cleanly. AgentDojo is the right next benchmark once a cloud-model or longer run is possible.
