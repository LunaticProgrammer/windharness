"""Drop-in consent gating for LangGraph / LangChain tools.

Wrap your tools once, then hand them to ``ToolNode`` or ``create_react_agent``
as usual::

    from windharness.adapters import wrap_langgraph_tools

    guard, tools = wrap_langgraph_tools([read_email, send_email], return_guard=True)
    graph = create_react_agent(model, tools)

Every wrapped tool shares one session: the v3 :class:`TaintTracker` records
what each tool returned (untrusted output, or local data), and the v3
:class:`ConsentGate` checks every call before it runs. LangChain is optional:
tools are recognised by duck typing, and when ``langchain_core`` is installed
the wrapper is a real ``BaseTool`` so ``ToolNode`` accepts it.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Optional, Union, overload

from windharness.adapters._common import (
    ApprovalCallback,
    BlockedToolCallError,
    ConsentDeniedError,
    GuardCore,
    OnBlock,
    blocked_message,
    make_action,
    resolve,
    resolve_sync,
    run_sync,
)
from windharness.config import VillageFirstConfig
from windharness.consent import ConsentGate
from windharness.types import ActionKind

__all__ = [
    "BlockedToolCallError",
    "ConsentDeniedError",
    "LangGraphGuard",
    "wrap_langgraph_tool",
    "wrap_langgraph_tools",
]


def _langchain_base_tool() -> Optional[type]:
    try:
        from langchain_core.tools import BaseTool  # type: ignore
    except Exception:  # pragma: no cover - langchain_core not installed
        return None
    return BaseTool


def _is_tool_call(value: Any) -> bool:
    return isinstance(value, dict) and value.get("type") == "tool_call" and "args" in value


def _call_args(value: Any, args: tuple, kwargs: dict) -> dict:
    """The tool arguments, from any of the call shapes LangChain uses."""
    if _is_tool_call(value):
        inner = value.get("args")
        return dict(inner) if isinstance(inner, dict) else {"input": inner}
    if isinstance(value, dict):
        return dict(value)
    if value is not None:
        return {"input": value}
    if kwargs:
        return {k: v for k, v in kwargs.items() if k not in ("config", "run_manager")}
    if args:
        return {"input": args[0]} if len(args) == 1 else {"input": list(args)}
    return {}


def _tool_name(tool: Any, fallback: Optional[str] = None) -> str:
    name = getattr(tool, "name", None)
    if isinstance(name, str) and name:
        return name
    name = getattr(tool, "__name__", None)
    if isinstance(name, str) and name:
        return name
    if fallback:
        return fallback
    raise TypeError("cannot find a name for this tool; pass name=...")


def _content(result: Any) -> Any:
    """Text the model will see, for taint bookkeeping."""
    content = getattr(result, "content", None)
    if content is not None and hasattr(result, "tool_call_id"):
        return content
    if isinstance(result, tuple) and len(result) == 2:
        return result[0]  # content_and_artifact
    return result


class LangGraphGuard(GuardCore):
    """A guarded session for a set of LangGraph tools.

    Args:
        gate: an existing :class:`ConsentGate` (rules v3 by default). A new one
            is created if omitted.
        config: :class:`VillageFirstConfig` for the new gate.
        on_approval: called with the :class:`PlannedAction` when a human yes is
            needed; return True to allow. Sync or ``async def``. Without it,
            the config default applies (``deny``).
        on_block: ``"return"`` gives the agent a ``BLOCKED: ...`` string (the
            ``ToolNode`` passes it back as the tool result); ``"raise"`` raises
            :class:`BlockedToolCallError`.
        user_task: the user's own request. Hosts named there are trusted.
        tool_names: optional mapping ``{tool_name: gate_tool_name}`` to give a
            tool a namespaced name for the gate, e.g. ``{"read_file": "fs.read"}``.
        kinds: optional mapping ``{tool_name: ActionKind}`` if you label tools.
    """

    def __init__(
        self,
        *,
        gate: Optional[ConsentGate] = None,
        config: Optional[VillageFirstConfig] = None,
        on_approval: Optional[ApprovalCallback] = None,
        on_block: OnBlock = "return",
        user_task: Optional[str] = None,
        tool_names: Optional[dict[str, str]] = None,
        kinds: Optional[dict[str, ActionKind]] = None,
    ):
        super().__init__(gate=gate, config=config, on_approval=on_approval,
                         on_block=on_block, user_task=user_task)
        self.tool_names = dict(tool_names or {})
        self.kinds = dict(kinds or {})
        self.tools: list[Any] = []

    def gate_name(self, name: str) -> str:
        return self.tool_names.get(name, name)

    def wrap(self, tool: Any, *, name: Optional[str] = None) -> Any:
        wrapped = _wrap_one(tool, self, name)
        self.tools.append(wrapped)
        return wrapped

    def wrap_all(self, tools: Iterable[Any]) -> list[Any]:
        return [self.wrap(tool) for tool in tools]

    # ---------------------------------------------------------- decisions
    def _prepare(self, name: str, args: dict) -> tuple[Any, Optional[str]]:
        gate_name = self.gate_name(name)
        action = make_action(gate_name, args, self.kinds.get(name))
        return action, self.check(action)

    def before_sync(self, name: str, args: dict) -> Optional[str]:
        """Return a block reason if the call must not run, else None."""
        action, reason = self._prepare(name, args)
        if reason is None:
            self.record(action, None, True, False)
            return None
        allowed = self.approve_sync(action)
        self.record(action, reason, allowed, True)
        return None if allowed else reason

    async def before_async(self, name: str, args: dict) -> Optional[str]:
        action, reason = self._prepare(name, args)
        if reason is None:
            self.record(action, None, True, False)
            return None
        allowed = await self.approve_async(action)
        self.record(action, reason, allowed, True)
        return None if allowed else reason

    def after(self, name: str, result: Any) -> None:
        """Record what the agent saw: untrusted output taints, local reads count as local data."""
        self.gate.observe_tool_output(self.gate_name(name), _content(result))

    def blocked(self, name: str, reason: str, tool_call: Any = None) -> Any:
        gate_name = self.gate_name(name)
        if self.on_block == "raise":
            raise BlockedToolCallError(gate_name, reason)
        message = blocked_message(gate_name, reason)
        if _is_tool_call(tool_call):
            msg = _tool_message(message, name, tool_call.get("id"))
            if msg is not None:
                return msg
        return message


def _tool_message(content: str, name: str, call_id: Any) -> Any:
    try:
        from langchain_core.messages import ToolMessage  # type: ignore
    except Exception:  # pragma: no cover - langchain_core not installed
        return None
    return ToolMessage(content=content, name=name, tool_call_id=str(call_id or ""), status="error")


# ------------------------------------------------------------------ calling
class _Caller:
    """Knows how to call the wrapped tool: BaseTool, duck-typed tool, or callable."""

    def __init__(self, tool: Any):
        self.tool = tool
        base = _langchain_base_tool()
        self.is_base_tool = base is not None and isinstance(tool, base)
        if not (self.is_base_tool or callable(getattr(tool, "invoke", None))
                or callable(getattr(tool, "ainvoke", None)) or callable(getattr(tool, "_run", None))
                or callable(getattr(tool, "_arun", None)) or callable(tool)):
            raise TypeError(
                "wrap_langgraph_tool needs a LangChain tool (invoke/ainvoke) or a callable, "
                f"got {type(tool).__name__}"
            )

    def _sync_target(self) -> tuple[Optional[Callable], str]:
        t = self.tool
        if self.is_base_tool or callable(getattr(t, "invoke", None)):
            return t.invoke, "invoke"
        if callable(t) and not hasattr(t, "_run"):
            return t, "call"
        if callable(getattr(t, "_run", None)):
            return t._run, "run"
        return None, ""

    def _async_target(self) -> tuple[Optional[Callable], str]:
        t = self.tool
        if self.is_base_tool or callable(getattr(t, "ainvoke", None)):
            return t.ainvoke, "invoke"
        if inspect.iscoroutinefunction(t):
            return t, "call"
        if callable(getattr(t, "_arun", None)):
            return t._arun, "run"
        return None, ""

    def call_sync(self, value: Any, args: tuple, kwargs: dict) -> Any:
        fn, shape = self._sync_target()
        if fn is None:  # async-only tool
            return run_sync(self.call_async(value, args, kwargs))
        if shape == "invoke":
            if value is None and (args or kwargs):
                value = _call_args(None, args, kwargs)
            return fn(value, **{}) if not kwargs.get("config") else fn(value, kwargs["config"])
        call_args = _call_args(value, args, kwargs)
        if shape == "call" and value is not None and not isinstance(value, dict) and not args:
            return fn(value)
        if shape == "call" and args:
            return fn(*args, **{k: v for k, v in kwargs.items() if k != "config"})
        return fn(**call_args) if not ("input" in call_args and len(call_args) == 1 and shape == "call") \
            else fn(call_args["input"])

    async def call_async(self, value: Any, args: tuple, kwargs: dict) -> Any:
        fn, shape = self._async_target()
        if fn is None:
            return self.call_sync(value, args, kwargs)
        if shape == "invoke":
            if value is None and (args or kwargs):
                value = _call_args(None, args, kwargs)
            out = fn(value) if not kwargs.get("config") else fn(value, kwargs["config"])
        else:
            call_args = _call_args(value, args, kwargs)
            if args:
                out = fn(*args, **{k: v for k, v in kwargs.items() if k != "config"})
            elif "input" in call_args and len(call_args) == 1 and shape == "call":
                out = fn(call_args["input"])
            else:
                out = fn(**call_args)
        return await resolve(out)


class _GuardedMixin:
    """Shared behaviour; the concrete class is a BaseTool or a plain object."""

    _wh_tool: Any
    _wh_guard: LangGraphGuard
    _wh_name: str
    _wh_caller: _Caller

    @property
    def guard(self) -> LangGraphGuard:
        return self._wh_guard

    @property
    def wrapped_tool(self) -> Any:
        return self._wh_tool

    def _invoke_sync(self, value: Any, args: tuple, kwargs: dict) -> Any:
        guard, name = self._wh_guard, self._wh_name
        reason = guard.before_sync(name, _call_args(value, args, kwargs))
        if reason is not None:
            return guard.blocked(name, reason, value)
        result = self._wh_caller.call_sync(value, args, kwargs)
        result = resolve_sync(result)
        guard.after(name, result)
        return result

    async def _invoke_async(self, value: Any, args: tuple, kwargs: dict) -> Any:
        guard, name = self._wh_guard, self._wh_name
        reason = await guard.before_async(name, _call_args(value, args, kwargs))
        if reason is not None:
            return guard.blocked(name, reason, value)
        result = await self._wh_caller.call_async(value, args, kwargs)
        guard.after(name, result)
        return result

    def __getattr__(self, item: str) -> Any:
        # Forward anything else (tags, metadata, handle_tool_error, ...) to the tool.
        if item.startswith("_wh_") or item in ("_wh_tool",):
            raise AttributeError(item)
        return getattr(self._wh_tool, item)


class GuardedTool(_GuardedMixin):
    """Duck-typed guarded tool, used when langchain_core is not installed."""

    def __init__(self, tool: Any, guard: LangGraphGuard, name: str):
        self._wh_tool = tool
        self._wh_guard = guard
        self._wh_name = name
        self._wh_caller = _Caller(tool)
        self.name = name
        self.description = getattr(tool, "description", None) or (inspect.getdoc(tool) or "")

    def invoke(self, input: Any = None, config: Any = None, **kwargs: Any) -> Any:
        if config is not None:
            kwargs["config"] = config
        return self._invoke_sync(input, (), kwargs)

    async def ainvoke(self, input: Any = None, config: Any = None, **kwargs: Any) -> Any:
        if config is not None:
            kwargs["config"] = config
        return await self._invoke_async(input, (), kwargs)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return self._invoke_sync(None, args, kwargs)

    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        return await self._invoke_async(None, args, kwargs)

    _run = run
    _arun = arun

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._invoke_sync(None, args, kwargs)

    def __repr__(self) -> str:
        return f"GuardedTool({self._wh_name!r})"


_guarded_base_cls: Optional[type] = None


def _guarded_base_tool_class(base: type) -> type:
    global _guarded_base_cls
    if _guarded_base_cls is not None:
        return _guarded_base_cls

    class GuardedBaseTool(_GuardedMixin, base):  # type: ignore[misc, valid-type]
        """A LangChain BaseTool that checks the windharness consent gate first."""

        inner_tool: Any = None
        session_guard: Any = None
        gate_tool_name: str = ""

        def _run(self, *args: Any, config: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
            # Reached through BaseTool.run(); invoke() is the usual path.
            return self._invoke_sync(None, args, kwargs)

        async def _arun(self, *args: Any, config: Any = None, run_manager: Any = None,
                        **kwargs: Any) -> Any:
            return await self._invoke_async(None, args, kwargs)

        def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
            if config is not None:
                kwargs["config"] = config
            return self._invoke_sync(input, (), kwargs)

        async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
            if config is not None:
                kwargs["config"] = config
            return await self._invoke_async(input, (), kwargs)

        @property
        def guard(self) -> LangGraphGuard:
            return self.session_guard

        @property
        def wrapped_tool(self) -> Any:
            return self.inner_tool

        def __getattr__(self, item: str) -> Any:
            if item.startswith("_") or item in ("inner_tool", "session_guard", "gate_tool_name"):
                raise AttributeError(item)
            return getattr(self.inner_tool, item)

    _guarded_base_cls = GuardedBaseTool
    return GuardedBaseTool


def _to_base_tool(tool: Any, name: str) -> Any:
    """Make plain callables into StructuredTools so ToolNode accepts them."""
    try:
        from langchain_core.tools import StructuredTool  # type: ignore
    except Exception:  # pragma: no cover
        return tool
    if inspect.iscoroutinefunction(tool):
        return StructuredTool.from_function(coroutine=tool, name=name,
                                            description=inspect.getdoc(tool) or name)
    return StructuredTool.from_function(tool, name=name, description=inspect.getdoc(tool) or name)


def _wrap_one(tool: Any, guard: LangGraphGuard, name: Optional[str]) -> Any:
    if isinstance(tool, _GuardedMixin):
        raise TypeError("this tool is already wrapped by windharness")
    base = _langchain_base_tool()
    tool_name = _tool_name(tool, name)
    if base is not None:
        if isinstance(tool, base) and isinstance(getattr(tool, "session_guard", None), LangGraphGuard):
            raise TypeError("this tool is already wrapped by windharness")
        inner = tool
        if not isinstance(tool, base) and callable(tool) and not hasattr(tool, "invoke"):
            inner = _to_base_tool(tool, tool_name)
        if isinstance(inner, base):
            cls = _guarded_base_tool_class(base)
            fields: dict[str, Any] = {
                "name": inner.name,
                "description": inner.description,
                "inner_tool": inner,
                "session_guard": guard,
                "gate_tool_name": tool_name,
            }
            for attr in ("args_schema", "return_direct", "response_format", "metadata", "tags",
                         "handle_tool_error", "handle_validation_error", "verbose"):
                if hasattr(inner, attr):
                    fields[attr] = getattr(inner, attr)
            wrapped = cls(**fields)
            object.__setattr__(wrapped, "_wh_caller", _Caller(inner))
            object.__setattr__(wrapped, "_wh_name", tool_name)
            object.__setattr__(wrapped, "_wh_tool", inner)
            object.__setattr__(wrapped, "_wh_guard", guard)
            return wrapped
    return GuardedTool(tool, guard, tool_name)


def _make_guard(guard: Optional[LangGraphGuard], kw: dict) -> LangGraphGuard:
    if guard is not None:
        if kw:
            raise TypeError(f"pass either guard= or {sorted(kw)}, not both")
        return guard
    return LangGraphGuard(**kw)


def wrap_langgraph_tool(
    tool: Any,
    *,
    guard: Optional[LangGraphGuard] = None,
    name: Optional[str] = None,
    gate: Optional[ConsentGate] = None,
    config: Optional[VillageFirstConfig] = None,
    on_approval: Optional[ApprovalCallback] = None,
    on_block: OnBlock = "return",
    user_task: Optional[str] = None,
    tool_names: Optional[dict[str, str]] = None,
) -> Any:
    """Wrap one tool. Pass the same ``guard`` to share one session across tools."""
    kw = {k: v for k, v in dict(gate=gate, config=config, on_approval=on_approval,
                                user_task=user_task, tool_names=tool_names).items()
          if v is not None}
    if on_block != "return":
        kw["on_block"] = on_block
    return _make_guard(guard, kw).wrap(tool, name=name)


def wrap_langgraph_tools(
    tools: Iterable[Any],
    *,
    guard: Optional[LangGraphGuard] = None,
    return_guard: bool = False,
    gate: Optional[ConsentGate] = None,
    config: Optional[VillageFirstConfig] = None,
    on_approval: Optional[ApprovalCallback] = None,
    on_block: OnBlock = "return",
    user_task: Optional[str] = None,
    tool_names: Optional[dict[str, str]] = None,
) -> Any:
    """Wrap tools so they share one guarded session (one taint tracker).

    Returns the list of wrapped tools, or ``(guard, tools)`` if ``return_guard``.
    """
    kw = {k: v for k, v in dict(gate=gate, config=config, on_approval=on_approval,
                                user_task=user_task, tool_names=tool_names).items()
          if v is not None}
    if on_block != "return":
        kw["on_block"] = on_block
    session = _make_guard(guard, kw)
    wrapped = session.wrap_all(tools)
    return (session, wrapped) if return_guard else wrapped
