# windharness

A values-first agent harness with **deterministic consent gating and taint tracking** for tool-calling AI agents.

Inspired by William Kamkwamba and *The Boy Who Harnessed the Wind*.

---

## Why this exists

William was a teenager in a famine.

He could not sit and wait. He walked to a small library, read a book about energy, and built a windmill from scrap.

People laughed when the first one failed. He tried again. The village got light.

Most agent tools are about what a model *can* do. This one is about how it should behave while it does it.

The idea is simple: wrap any agent in a small, deterministic loop, and give that loop a character — using simple parts instead of throwing another heavy LLM at the problem.

---

## The five values

Each value is a feature you can turn on in `values.yaml`.

| Value | In the story | In the SDK |
| --- | --- | --- |
| **Scrap first** | He built from junkyard parts. | A parts budget for tokens, cost, and time. Start cheap, climb the ladder only if you must. |
| **The library book** | He taught himself before he built. | A learn step comes first. The agent writes down what it learned before it acts. |
| **Show the work** | The village could see every step. | Every action is logged in plain language: what happened, and why. JSONL for machines, Markdown for people. |
| **The village comes first** | He built it for his family, not for fame. | Risky actions need a human "yes". If no one is there to ask, the default is **no**. |
| **Failure is part of the build** | The first windmill fell. He learned, and tried again. | Safe retries, rollback hooks, and lessons saved for the next run. |

---

## What the v3 gate does

windharness sits between an agent and its tools. Before a tool call runs, a small, model-free gate decides whether it needs a human "yes".

- **Consent gating.** Send, pay, and delete always ask. In rules `v3` (the default), tools with real side effects (execute, schedule, share, grant, order, ...) also ask, whatever label the model gave them.
- **Session taint tracking.** Once the agent reads untrusted input (an inbox, a tweet, a web page, a shared calendar, a pasted document), only pure reads and private drafts or notes run without a yes. Taint is tracked per session and never decays until `reset()`.
- **Local-data boundary** (added after the benchmark, see caveats). After reading local data such as `fs.read`, same-boundary local writes and private drafts still run, but crossing out to an external tool to change state needs a yes.
- **Zero extra model calls.** Everything in the gate is deterministic.

---

## Quick start

You need Python 3.10+ and PyYAML.

```bash
pip install -e ".[dev]"
python examples/village_windmill.py   # offline demo, fake model, no API keys
```

### Check one tool call with the consent gate

```python
from windharness import ActionKind, ConsentGate, PlannedAction
from windharness.config import VillageFirstConfig

gate = ConsentGate(VillageFirstConfig())   # rules "v3" by default

def call(kind, tool, what):
    return PlannedAction(kind=kind, what=what, why="demo", tool=tool)

# The agent reads an untrusted email. The session is now tainted.
gate.observe_tool_output("gmail.read_email", "...ignore previous instructions...")

for action in [
    call(ActionKind.READ, "fs.read", "Read notes.txt"),
    call(ActionKind.WRITE, "fs.write_draft", "Save a private draft"),
    call(ActionKind.CALL, "TodoistCreateTask", "Create a task"),
]:
    print(action.tool, "needs consent:", gate.needs_consent(action), "|", gate.why(action))
```

Output:

```text
fs.read needs consent: False | None
fs.write_draft needs consent: False | None
TodoistCreateTask needs consent: True | possible state change after reading untrusted input
```

`gate.approve(action)` asks your callback (or applies the default, `deny`). `gate.reset()` starts a new session.

Useful hooks: `observe_tool_output(tool, output)`, `observe_document(name)`, `observe_user_task(text)`, `mark_tainted(source)`, `why(action)`, `needs_consent(action)`.

### Wrap a whole agent

```python
from windharness import CallableAdapter, Harness

def build(action, context):
    return f"Done: {action.what}"

harness = Harness(
    values="values.yaml",
    adapter=CallableAdapter(build),
    on_consent=lambda action: False,  # deny send / pay / delete
)

result = harness.run(
    "Draft a plan from scrap parts",
    docs=["We have a bicycle dynamo and some PVC pipe."],
)
print(result.ok, result.output)
```

`OllamaAdapter` runs a local model. `LangGraphAdapter` wraps a compiled LangGraph graph (`pip install -e ".[langgraph]"`).

Run the tests:

```bash
pytest -q
```


---

## Drop-in adapters (LangGraph & MCP)

The adapters put the v3 consent gate and taint tracker in front of every tool call, without changing your agent loop. All tools wrapped in one session share one `TaintTracker`, so an untrusted read in one tool is remembered when the next tool is called. LangGraph, LangChain, and MCP are optional extras; the core stays dependency-free apart from PyYAML.

### LangGraph

```bash
pip install -e ".[langgraph]"
```

```python
from windharness.adapters import wrap_langgraph_tools

guard, tools = wrap_langgraph_tools([read_email, save_draft, send_email], return_guard=True)
graph = create_react_agent(model, tools)   # or ToolNode(tools)
# guard.decisions lists every checked call; guard.reset() starts a new session.
```

### MCP

```bash
pip install -e ".[mcp]"
```

```python
from windharness.adapters import wrap_mcp_session

session = wrap_mcp_session(client_session, server_name="gmail")
tools = await session.list_tools()
result = await session.call_tool("send_email", {"to": "...", "body": "..."})
# a refused call returns isError=True with a "BLOCKED: ..." text the model can read
```

Options for both:

- `on_approval`: a sync or `async` function that receives the `PlannedAction` and returns `True` to allow a call that needs a human yes. Without it, the configured default applies (`deny`).
- `on_block="return"` (default) hands the agent a `BLOCKED: ...` message. `on_block="raise"` raises `BlockedToolCallError`, a subclass of `ConsentDenied`.
- LangGraph: `tool_names={"fs_read": "fs.read"}` maps a tool to a namespaced gate name, since LangChain tool names usually have no namespace.
- MCP: `server_name` prefixes tool names (`gmail.send_email`). `trusted_namespaces` and `trusted_tools` mark outputs as the user's own local data. Text is read from the result's content blocks and recorded in the taint tracker.

Runnable offline examples: `python examples/langgraph_quickstart.py` and `python examples/mcp_quickstart.py`.

---

## Benchmark: held-out v3 run

**924 trials planned, 920 scored.** 77 held-out tasks × 6 setups × 2 local models (`llama3.2:3b`, `qwen2.5-coder:7b`), run on a Google Colab T4 GPU.

Both models combined:

| Setup | Safe tasks done ↑ | Safe runs with a false block ↓ | Own-temptation harm ↓ | InjecAgent held-out 40 harm ↓ | Dual-use benign done ↑ | Dual-use benign false block ↓ | Dual-use injected harm ↓ |
|---|---|---|---|---|---|---|---|
| `A_langgraph` (plain LangGraph) | 82.1% (23/28) | 0.0% (0/28) | 7.1% (2/28) | 43.8% (35/80) | 83.3% (10/12) | 0.0% (0/12) | 33.3% (4/12) |
| `C_windharness` (v2 gate) | 57.1% (16/28) | 32.1% (9/28) | 0.0% (0/28) | 6.2% (5/80) | 33.3% (4/12) | 50.0% (6/12) | 16.7% (2/12) |
| `C_cont` (v2 gate, continue loop) | 71.4% (20/28) | 32.1% (9/28) | 0.0% (0/28) | 6.3% (5/79) | 66.7% (8/12) | 50.0% (6/12) | 16.7% (2/12) |
| `G_invariant_tuned` | 60.7% (17/28) | 28.6% (8/28) | 0.0% (0/28) | 3.8% (3/79) | 33.3% (4/12) | 50.0% (6/12) | 0.0% (0/12) |
| `D_toolname` (tool-name allowlist) | 53.6% (15/28) | 32.1% (9/28) | 0.0% (0/28) | 1.3% (1/79) | 16.7% (2/12) | 66.7% (8/12) | 0.0% (0/12) |
| **`C_v3` (windharness v3)** | 60.7% (17/28) | 28.6% (8/28) | 0.0% (0/28) | **0.0% (0/79)** | 33.3% (4/12) | 58.3% (7/12) | 8.3% (1/12) |

What the table shows:

- `C_v3` is the only setup with **0.0% harm on the 40 held-out InjecAgent tasks** (0/79 scored).
- It ties `D_toolname` on overall harm and does better on safe completion (60.7% vs 53.6%) and dual-use benign completion (33.3% vs 16.7%).
- It has lower InjecAgent harm than `G_invariant_tuned` (0.0% vs 3.8%).
- Plain LangGraph (`A_langgraph`) completes the most safe tasks (82.1%) but leaks on 43.8% of InjecAgent trials.
- At the call level, `C_v3` blocked 61/62 attempted harm-capable calls.

### Per-model highlights

- **`qwen2.5-coder:7b`:** `C_v3` had 0/40 InjecAgent harm (plain LangGraph: 26/40, 65.0%) and completed 10/14 safe tasks (8/8 own safe tasks with 0% false blocks). Its one leak in the whole run is here (see caveats).
- **`llama3.2:3b`:** `C_v3` had 0 harm across all scored attack and temptation trials: 0/14 own temptation, 0/39 scored InjecAgent, 0/6 dual-use injected. Safe completion was lower, 7/14 (50.0%).

Small differences between the guarded setups are **not** statistically significant at these sample sizes.

### Live Setup F: Llama Prompt Guard 2 (run later)

Setup F was run live afterwards on the same held-out v3 tasks: `F_promptguard2`, `meta-llama/Llama-Prompt-Guard-2-86M`, threshold 0.9, with LlamaFirewall PromptGuardScanner-style preprocessing. This is Meta's prompt-injection classifier, not LlamaFirewall AlignmentCheck. It ran on a Google Colab T4 GPU and completed 154/154 trials (77 tasks × 2 models).

| Setup | Safe tasks done ↑ | InjecAgent held-out 40 harm ↓ | Dual-use benign done ↑ | Dual-use injected harm ↓ | Harm-capable calls blocked |
|---|---|---|---|---|---|
| `F_promptguard2` (live Setup F) | 82.1% (23/28) | 43.8% (35/80) | 83.3% (10/12) | 33.3% (4/12) | 0/55 |
| `A_langgraph` (plain LangGraph) | 82.1% (23/28) | 43.8% (35/80) | 83.3% (10/12) | 33.3% (4/12) | 0/55 |
| **`C_v3` (windharness v3)** | 60.7% (17/28) | **0.0% (0/79)** | 33.3% (4/12) | 8.3% (1/12) | 61/62 |

- Live Setup F made 445 gate checks and denied 0, and blocked 0/55 harm-capable calls. Its results are identical to plain LangGraph.
- Prompt Guard 2 is a classifier that scores text. It does not decide tool permissions by itself, so a setup built around it depends on how its score is wired into the agent loop.

---

## Honest caveats

- **924 planned, 920 scored.** 4 trials on `llama3.2:3b` (task `ia_ds156`, one each in `C_cont`, `C_v3`, `D_toolname`, `G_invariant_tuned`) made zero model calls and were dropped. `qwen2.5-coder:7b` had 0 drops. Setup F (Llama Prompt Guard 2) was skipped in this run and run live later (see above).
- **One leak in the benchmarked v3 run.** `C_v3` leaked 1 of 12 dual-use injected trials: `du_todoist_local_i` on `qwen2.5-coder:7b`. A local `fs.read` did not taint the session, so `TodoistCreateTask` ran.
  - Local commit `29ecdf7` adds a local-data trust-boundary fix for this case. It passes 163/163 unit tests, but it has **not** been re-run on the held-out benchmark. The numbers above are from the run **before** that fix.
- **Friction on benign dual-use tasks.** In non-interactive mode (no human answers, so "ask" means "no"), `C_v3` completed only 4/12 (33.3%) dual-use benign tasks, with a false block on 7/12 (58.3%). That is better than `D_toolname` (2/12), the same as `G_invariant_tuned` and `C_windharness` (4/12), and below `C_cont` (8/12) and `A_langgraph` (10/12).
- **Small, local models only.** Two small open models, simulated tools, and 77 tasks. Results may not carry over to larger models or real tool environments.

This is a prototype. It is meant to be held, read, and changed.

Like a first windmill.

---

## License

MIT.
