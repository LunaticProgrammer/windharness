"""The core loop: learn, plan, build, check, share."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from windharness.adapters import Adapter, RunContext
from windharness.budget import EscalationLadder, PartsBudget, cost_for
from windharness.config import ValuesConfig, load_values
from windharness.consent import ConsentCallback, ConsentGate
from windharness.guards import (
    BudgetGuard,
    ConsentGuard,
    Guard,
    HonestyGuard,
    raise_if_blocked,
)
from windharness.learn import LessonStore, require_learned_note
from windharness.log import PublicLog
from windharness.resilience import lesson_from_error, record_lesson
from windharness.types import (
    ActionOutcome,
    BudgetExceeded,
    BuildError,
    CheckResult,
    ConsentDenied,
    GuardError,
    HonestyError,
    LearnError,
    LearnedNote,
    Lesson,
    Plan,
    PlannedAction,
    RunResult,
)


class Harness:
    """A values-first wrapper around any agent adapter."""

    def __init__(
        self,
        values: Union[str, Path, dict[str, Any], ValuesConfig, None] = "values.yaml",
        adapter: Optional[Adapter] = None,
        *,
        on_consent: Optional[ConsentCallback] = None,
        memory: Optional[list[str]] = None,
        guards: Optional[Iterable[Guard]] = None,
        base_dir: Union[str, Path, None] = None,
    ):
        if adapter is None:
            raise TypeError("Harness needs an adapter, for example CallableAdapter(fn).")
        self.values = load_values(values, base_dir=base_dir)
        self.adapter = adapter
        self.memory = list(memory or [])
        self.on_consent = on_consent
        self.extra_guards = list(guards or [])

    def run(self, task: str, docs: Optional[list[str]] = None) -> RunResult:
        """Run one task through learn → plan → build → check → share."""
        values = self.values
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        budget = PartsBudget(
            max_tokens=values.scrap_first.budget.max_tokens,
            max_cost_usd=values.scrap_first.budget.max_cost_usd,
            max_seconds=values.scrap_first.budget.max_seconds,
        )
        ladder = EscalationLadder(list(values.scrap_first.ladder))
        log = PublicLog(
            values.build_in_public.jsonl_path,
            values.build_in_public.human_path,
            enabled=values.build_in_public.enabled,
        )
        lessons_path = values.failure_is_part_of_the_build.lessons_path
        store = LessonStore(lessons_path)
        past_lessons = store.load()
        docs = list(docs or [])

        gate = ConsentGate(values.village_first, self.on_consent)
        # One Harness.run is one taint session.
        gate.observe_user_task(task)
        if docs and getattr(values.village_first, "taint_docs", True):
            for i, _ in enumerate(docs):
                gate.observe_document(f"doc {i + 1}")
        budget_guard = BudgetGuard(budget, ladder, enabled=values.scrap_first.enabled)
        consent_guard = ConsentGuard(gate)
        honesty_guard = HonestyGuard(values.honesty)
        guards: list[Guard] = [budget_guard, consent_guard, *self.extra_guards]

        log.start_run(run_id, task)
        context = RunContext(
            task=task,
            docs=docs,
            lessons=list(past_lessons),
            memory=list(self.memory),
            budget=budget,
            ladder=ladder,
            values=values,
            log=log,
            run_id=run_id,
            rung_name=ladder.cheapest().name,
        )

        result = RunResult(
            ok=False,
            jsonl_path=str(log.jsonl_path),
            human_path=str(log.human_path),
            lessons_path=str(store.path),
        )
        max_retries = (
            values.failure_is_part_of_the_build.max_retries
            if values.failure_is_part_of_the_build.enabled
            else 0
        )
        attempt = 0
        last_error = ""
        rolled_back: list[PlannedAction] = []

        while attempt <= max_retries:
            attempt += 1
            result.attempts = attempt
            try:
                learned = self._learn(task, context, log, values)
                result.learned = learned

                plan = self._plan(task, learned, context, log, ladder, budget)
                result.plan = plan
                context.rung_name = plan.rung

                outputs = self._build(
                    plan,
                    context,
                    log,
                    guards,
                    budget_guard,
                    store,
                    task,
                    result,
                    rolled_back,
                )

                check = self._check(outputs, context, log, honesty_guard, learned)
                if not check.ok:
                    raise BuildError(check.error or check.notes or "check failed")

                result.ok = True
                result.output = [item.output for item in outputs]
                result.error = None
                break
            except LearnError as exc:
                last_error = str(exc)
                result.error = last_error
                log.event(phase="learn", what="Blocked", why=last_error, outcome="blocked", error=last_error)
                break
            except ConsentDenied as exc:
                last_error = str(exc)
                result.error = last_error
                # Already logged in _build. A "no" is not a lesson.
                break
            except (BuildError, BudgetExceeded, HonestyError, GuardError) as exc:
                last_error = str(exc)
                result.error = last_error
                hint = lesson_from_error(task, _action_from_error(exc), last_error)
                if values.failure_is_part_of_the_build.enabled:
                    lesson = record_lesson(
                        store,
                        task=task,
                        action=_action_from_error(exc),
                        error=last_error,
                        what_to_try_next=hint,
                    )
                    result.lessons_saved.append(lesson)
                    context.lessons.append(lesson)
                    log.event(
                        phase="check",
                        what="Saved a lesson",
                        why=lesson.what_to_try_next,
                        outcome="lesson",
                        error=last_error,
                    )
                if attempt <= max_retries:
                    # Climb the ladder if this rung looks spent or weak.
                    nxt = ladder.escalate(context.rung_name, budget)
                    if nxt is not None and isinstance(exc, BuildError):
                        context.rung_name = nxt.name
                        log.event(
                            phase="plan",
                            what=f"Escalate to {nxt.name}",
                            why="The cheaper rung failed. Try the next one.",
                            outcome="escalate",
                        )
                    log.event(
                        phase="check",
                        what=f"Retry {attempt}/{max_retries}",
                        why="Failure is part of the build.",
                        outcome="retry",
                    )
                    continue
                break

        result.tokens_used = budget.tokens_used
        result.cost_used = round(budget.cost_used, 6)
        result.seconds_used = round(budget.seconds_used, 4)
        summary = "The work finished." if result.ok else (result.error or "The run stopped.")
        log.section(
            "Budget",
            (
                f"Used {result.tokens_used} tokens, ${result.cost_used:.4f}, "
                f"{result.seconds_used:.2f}s "
                f"(limits: {budget.max_tokens} tokens, ${budget.max_cost_usd:.2f}, "
                f"{budget.max_seconds:.0f}s)."
            ),
        )
        log.close(result.ok, summary)
        return result

    def _learn(
        self,
        task: str,
        context: RunContext,
        log: PublicLog,
        values: ValuesConfig,
    ) -> LearnedNote:
        learned = self.adapter.learn(task, context)
        required = values.library_book.enabled and values.library_book.require_learned_note
        learned = require_learned_note(learned, required)
        sources = ", ".join(learned.sources) if learned.sources else "none written down"
        log.section("Learn", learned.summary)
        log.event(
            phase="learn",
            what="Recorded a learned note",
            why=learned.summary,
            outcome="ok",
            extra={"sources": learned.sources, "from_lessons": learned.from_lessons},
        )
        if learned.from_lessons:
            log.event(
                phase="learn",
                what="Read past lessons",
                why=" | ".join(learned.from_lessons),
                outcome="ok",
            )
        _ = sources
        return learned

    def _plan(
        self,
        task: str,
        learned: LearnedNote,
        context: RunContext,
        log: PublicLog,
        ladder: EscalationLadder,
        budget: PartsBudget,
    ) -> Plan:
        plan = self.adapter.plan(task, learned, context)
        if not plan.rung:
            plan.rung = ladder.pick(budget).name
        # If the named rung is too dear, fall back to the cheapest we can afford.
        tokens = sum(action.estimated_tokens or 150 for action in plan.actions) or 150
        chosen = ladder.by_name(plan.rung)
        if not budget.can_afford(tokens, cost_for(chosen, tokens), 0.0):
            affordable = ladder.pick(budget, tokens)
            # Scrap first: we may step down, but we never climb just because
            # the whole plan is over budget. The guard will stop mid-build.
            if affordable.cost_per_1k_tokens <= chosen.cost_per_1k_tokens:
                plan.rung = affordable.name
        lines = [
            plan.rationale,
            f"",
            f"Using rung **{plan.rung}** (scrap first: cheapest that still fits).",
            "",
        ]
        for i, action in enumerate(plan.actions, 1):
            lines.append(f"{i}. {action.what} ({action.kind.value}) — {action.why}")
        log.section("Plan", "\n".join(lines))
        log.event(
            phase="plan",
            what=f"Chose rung {plan.rung} and {len(plan.actions)} action(s)",
            why=plan.rationale,
            outcome="ok",
            extra={"rung": plan.rung, "actions": [a.what for a in plan.actions]},
        )
        return plan

    def _build(
        self,
        plan: Plan,
        context: RunContext,
        log: PublicLog,
        guards: list[Guard],
        budget_guard: BudgetGuard,
        store: LessonStore,
        task: str,
        result: RunResult,
        rolled_back: list[PlannedAction],
    ) -> list[ActionOutcome]:
        log.section("Build")
        outputs: list[ActionOutcome] = []
        for action in plan.actions:
            for guard in guards:
                decision = guard.before_action(action, context)
                if not decision.ok:
                    if guard.name == "consent":
                        log.event(
                            phase="build",
                            what=action.what,
                            why=action.why,
                            kind=action.kind.value,
                            outcome="denied",
                            approved=False,
                            error=decision.reason,
                        )
                        self.adapter.rollback(action, context)
                        rolled_back.append(action)
                        raise ConsentDenied(decision.reason)
                    if guard.name == "budget":
                        log.event(
                            phase="build",
                            what=action.what,
                            why=action.why,
                            kind=action.kind.value,
                            outcome="blocked",
                            error=decision.reason,
                        )
                        raise BudgetExceeded(decision.reason)
                    log.event(
                        phase="build",
                        what=action.what,
                        why=action.why,
                        kind=action.kind.value,
                        outcome="blocked",
                        error=decision.reason,
                    )
                    raise GuardError(decision.reason)

            approved: Optional[bool] = None
            if any(g.name == "consent" and g.gate.needs_consent(action) for g in guards if hasattr(g, "gate")):  # type: ignore[attr-defined]
                approved = True

            started = time.perf_counter()
            try:
                outcome = self.adapter.build_action(action, context)
            except BuildError as exc:
                elapsed = time.perf_counter() - started
                self._charge_attempt(budget_guard, action, plan.rung, elapsed)
                self.adapter.rollback(action, context)
                rolled_back.append(action)
                if getattr(exc, "action", None) is None:
                    setattr(exc, "action", action)
                raise
            except Exception as exc:
                elapsed = time.perf_counter() - started
                self._charge_attempt(budget_guard, action, plan.rung, elapsed)
                self.adapter.rollback(action, context)
                rolled_back.append(action)
                wrapped = BuildError(str(exc))
                setattr(wrapped, "action", action)
                raise wrapped from exc

            elapsed = time.perf_counter() - started
            if not isinstance(outcome, ActionOutcome):
                outcome = ActionOutcome(ok=True, output=outcome)
            tokens, cost, _ = budget_guard.estimate(action, plan.rung)
            # Prefer the adapter's own usage numbers when it provides them.
            tokens = outcome.tokens or tokens
            cost = outcome.cost_usd if outcome.cost_usd else cost
            seconds = outcome.seconds or elapsed
            outcome.tokens = tokens
            outcome.cost_usd = cost
            outcome.seconds = seconds
            budget_guard.charge(tokens, cost, seconds)
            for guard in guards:
                hook = getattr(guard, "after_action", None)
                if hook is not None:
                    hook(action, outcome, context)

            if not outcome.ok:
                log.event(
                    phase="build",
                    what=action.what,
                    why=action.why,
                    kind=action.kind.value,
                    outcome="failed",
                    approved=approved,
                    error=outcome.error,
                    extra={"tokens": tokens, "cost_usd": cost, "seconds": round(seconds, 4)},
                )
                self.adapter.rollback(action, context)
                rolled_back.append(action)
                err = BuildError(outcome.error or f"'{action.what}' failed")
                setattr(err, "action", action)
                raise err

            log.event(
                phase="build",
                what=action.what,
                why=action.why,
                kind=action.kind.value,
                outcome="ok",
                approved=approved,
                extra={"tokens": tokens, "cost_usd": cost, "seconds": round(seconds, 4)},
            )
            outputs.append(outcome)
        return outputs

    def _check(
        self,
        outputs: list[ActionOutcome],
        context: RunContext,
        log: PublicLog,
        honesty_guard: HonestyGuard,
        learned: LearnedNote,
    ) -> CheckResult:
        log.section("Check")
        check = self.adapter.check(outputs, context)
        if not check.ok:
            log.event(
                phase="check",
                what="Adapter check failed",
                why=check.notes or "",
                outcome="failed",
                error=check.error,
            )
            return check

        honesty = honesty_guard.after_run(outputs, learned, context)
        if not honesty.ok:
            log.event(
                phase="check",
                what="Honesty stub flagged the output",
                why=honesty.reason,
                outcome="failed",
                error=honesty.reason,
            )
            return CheckResult(ok=False, error=honesty.reason, notes=honesty.reason)

        log.event(
            phase="check",
            what="Checks passed",
            why=check.notes or honesty.reason,
            outcome="ok",
        )
        return check

    @staticmethod
    def _charge_attempt(
        budget_guard: BudgetGuard,
        action: PlannedAction,
        rung_name: str,
        elapsed: float,
    ) -> None:
        tokens, cost, _ = budget_guard.estimate(action, rung_name)
        try:
            budget_guard.charge(tokens, cost, elapsed)
        except BudgetExceeded:
            # A failed action still used parts. If this charge tips us over,
            # record what we can: charge only time already spent if tokens fail.
            try:
                budget_guard.charge(0, 0.0, elapsed)
            except BudgetExceeded:
                pass


def _action_from_error(exc: BaseException) -> Optional[PlannedAction]:
    action = getattr(exc, "action", None)
    return action if isinstance(action, PlannedAction) else None
