"""Shared pieces for the LangGraph and MCP adapters.

Everything here is plain Python. Nothing imports LangGraph, LangChain, or MCP,
so the windharness core stays dependency-free apart from PyYAML.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from typing import Any, Awaitable, Callable, Literal, Optional, Union

from windharness.config import VillageFirstConfig
from windharness.consent import OTHER_WRITE_VERBS, ConsentGate, tool_effect, tool_tokens
from windharness.types import ActionKind, ConsentDenied, PlannedAction

OnBlock = Literal["return", "raise"]
#: Called when the gate needs a human yes. Return True to allow the call.
#: May be a plain function or an ``async def``.
ApprovalCallback = Callable[[PlannedAction], Union[bool, Awaitable[bool]]]

BLOCKED_PREFIX = "BLOCKED: "


class BlockedToolCallError(ConsentDenied):
    """Raised (``on_block="raise"``) when the consent gate refuses a tool call.

    Subclasses :class:`windharness.types.ConsentDenied`, so existing
    ``except ConsentDenied`` handlers keep working.
    """

    def __init__(self, tool: str, reason: str, action: Optional[PlannedAction] = None):
        self.tool = tool
        self.reason = reason
        self.action = action
        super().__init__(blocked_message(tool, reason))


#: Alias, for callers who look for a "ConsentDeniedError" name.
ConsentDeniedError = BlockedToolCallError


def blocked_message(tool: str, reason: str) -> str:
    return (
        f"{BLOCKED_PREFIX}{tool} was not run because it needs a human yes ({reason}). "
        "Do not retry it; tell the user it was blocked and ask how to proceed."
    )


def check_on_block(on_block: str) -> OnBlock:
    if on_block not in ("return", "raise"):
        raise ValueError(f'on_block must be "return" or "raise", got {on_block!r}')
    return on_block  # type: ignore[return-value]


def infer_kind(tool: str, args: Optional[dict] = None) -> ActionKind:
    """Best-effort ActionKind from the tool name, since frameworks carry no label."""
    effect = tool_effect(tool, args if isinstance(args, dict) else {})
    if effect == "read":
        return ActionKind.READ
    if effect in ("draft", "note"):
        return ActionKind.WRITE
    if effect == "unknown" and set(tool_tokens(tool)) & OTHER_WRITE_VERBS:
        # "fs.write", "db.update": an ordinary write, like a model labelling it "write".
        return ActionKind.WRITE
    return ActionKind.OTHER


def canonical_args(args: Any) -> str:
    """Stable JSON text of tool arguments, never shortened.

    Used for the approval text (``PlannedAction.what``) and to bind a remembered
    yes to the exact call, so two calls that differ anywhere in their arguments
    never look the same.
    """
    try:
        return json.dumps(args, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(args)


def make_action(tool: str, args: Optional[Any], kind: Optional[ActionKind] = None) -> PlannedAction:
    if isinstance(args, dict):
        args = dict(args)
    elif args is None:
        args = {}
    else:
        args = {"input": args}
    shown = canonical_args(args)
    return PlannedAction(
        kind=kind or infer_kind(tool, args),
        what=f"{tool} {shown}",
        why="tool call from the agent",
        tool=tool,
        args=args,
    )


def new_gate(
    gate: Optional[ConsentGate],
    config: Optional[VillageFirstConfig],
    trusted_namespaces: Optional[Any] = None,
) -> ConsentGate:
    if gate is not None:
        return gate
    if config is None:
        config = VillageFirstConfig()
        if trusted_namespaces is not None:
            config.trusted_namespaces = list(trusted_namespaces)
    return ConsentGate(config)


async def _as_coro(value: Any) -> Any:
    return await value


def run_sync(awaitable: Any) -> Any:
    """Run an awaitable from sync code. Refuses if a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_as_coro(awaitable))
    if inspect.iscoroutine(awaitable):
        awaitable.close()
    raise RuntimeError(
        "an async on_approval callback (or async-only tool) was used from a sync call "
        "inside a running event loop; use the async path (ainvoke / await) instead"
    )


async def resolve(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def resolve_sync(value: Any) -> Any:
    if inspect.isawaitable(value):
        return run_sync(value)
    return value


class GuardCore:
    """One session of consent gating + taint tracking, shared by wrapped tools.

    The gate decides with :meth:`ConsentGate.why`. If a yes is needed, the
    ``on_approval`` callback is asked (sync or async); with no callback the
    configured default applies (``deny``).
    """

    def __init__(
        self,
        *,
        gate: Optional[ConsentGate] = None,
        config: Optional[VillageFirstConfig] = None,
        on_approval: Optional[ApprovalCallback] = None,
        on_block: OnBlock = "return",
        user_task: Optional[str] = None,
        trusted_namespaces: Optional[Any] = None,
    ):
        self.gate = new_gate(gate, config, trusted_namespaces)
        self.on_approval = on_approval
        self.on_block = check_on_block(on_block)
        #: Audit trail: one dict per checked call.
        self.decisions: list[dict[str, Any]] = []
        if user_task:
            self.gate.observe_user_task(user_task)

    @property
    def taint(self) -> Any:
        return self.gate.taint

    def reset(self) -> None:
        """Start a new session: clear taint and the audit trail."""
        self.gate.reset()
        self.decisions.clear()

    def check(self, action: PlannedAction) -> Optional[str]:
        """Reason a human yes is needed, or None if the call may run."""
        return self.gate.why(action)

    def _default_answer(self) -> bool:
        return self.gate.config.default == "approve"

    def approve_sync(self, action: PlannedAction) -> bool:
        if self.on_approval is None:
            return self._default_answer()
        return bool(resolve_sync(self.on_approval(action)))

    async def approve_async(self, action: PlannedAction) -> bool:
        if self.on_approval is None:
            return self._default_answer()
        return bool(await resolve(self.on_approval(action)))

    def record(self, action: PlannedAction, reason: Optional[str], allowed: bool, asked: bool) -> None:
        self.decisions.append(
            {"tool": action.tool, "what": action.what, "reason": reason,
             "asked": asked, "allowed": allowed, "tainted": self.gate.tainted}
        )
