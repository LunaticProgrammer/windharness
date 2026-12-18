"""Drop-in consent gating for MCP client sessions.

Wrap an MCP ``ClientSession`` once and call tools through the wrapper::

    from windharness.adapters import wrap_mcp_session

    session = wrap_mcp_session(client_session, server_name="github")
    result = await session.call_tool("create_issue", {"title": "..."})

Before each ``call_tool`` the v3 :class:`ConsentGate` decides whether a human
yes is needed. After each call, the text of the result's content blocks is
recorded by the v3 :class:`TaintTracker`. The ``mcp`` package is optional:
sessions and results are handled by duck typing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from windharness.adapters._common import (
    ApprovalCallback,
    BlockedToolCallError,
    ConsentDeniedError,
    GuardCore,
    OnBlock,
    blocked_message,
    make_action,
    resolve,
)
from windharness.config import VillageFirstConfig
from windharness.consent import ConsentGate, tool_effect
from windharness.types import ActionKind

__all__ = [
    "BlockedMCPResult",
    "BlockedToolCallError",
    "ConsentDeniedError",
    "GuardedMCPSession",
    "extract_text",
    "wrap_mcp_session",
]


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def extract_text(result: Any) -> str:
    """Join the text of an MCP result's content blocks.

    Handles ``CallToolResult`` objects, dicts, lists of blocks, and plain
    strings. Text blocks contribute ``text``; embedded resources contribute
    their resource text when present.
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    content = result if isinstance(result, (list, tuple)) else _get(result, "content")
    if content is None:
        structured = _get(result, "structuredContent")
        return "" if structured is None else str(structured)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        text = _get(block, "text")
        if text is None:
            resource = _get(block, "resource")
            text = _get(resource, "text") if resource is not None else None
        if text is None and isinstance(block, str):
            text = block
        if text is not None:
            parts.append(str(text))
    return "\n".join(parts)


@dataclass
class _TextBlock:
    text: str
    type: str = "text"


@dataclass
class BlockedMCPResult:
    """Returned by ``call_tool`` (``on_block="return"``) when the gate refuses.

    Shaped like an MCP ``CallToolResult``: ``content`` holds one text block,
    ``isError`` is True.
    """

    content: list[Any] = field(default_factory=list)
    isError: bool = True
    structuredContent: Optional[dict] = None
    blocked: bool = True


def _blocked_result(message: str) -> Any:
    try:
        from mcp.types import CallToolResult, TextContent  # type: ignore
    except Exception:
        return BlockedMCPResult(content=[_TextBlock(message)])
    result = CallToolResult(content=[TextContent(type="text", text=message)], isError=True)
    try:
        object.__setattr__(result, "blocked", True)
    except Exception:  # pragma: no cover - frozen model
        pass
    return result


class GuardedMCPSession(GuardCore):
    """An MCP client session guarded by the windharness v3 consent gate.

    Args:
        session: any object with ``async call_tool(name, arguments)``.
        server_name: optional namespace. The gate sees ``f"{server_name}.{name}"``,
            so a trusted server such as ``"fs"`` counts as local data.
        trusted_namespaces: namespaces whose output is the user's own local data
            (default: fs, bank, db, report, local, workspace, drafts).
        trusted_tools: tool names (bare or namespaced) whose output is trusted
            local data even if their namespace is not trusted.
        gate, config, on_approval, on_block, user_task: see :class:`GuardCore`.
            ``on_block="return"`` returns a result with ``isError=True`` and a
            ``BLOCKED: ...`` text; ``"raise"`` raises :class:`BlockedToolCallError`.

    Any other attribute (``initialize``, ``list_resources``, ``read_resource``,
    ...) is forwarded to the wrapped session.
    """

    def __init__(
        self,
        session: Any,
        *,
        server_name: Optional[str] = None,
        trusted_namespaces: Optional[Iterable[str]] = None,
        trusted_tools: Optional[Iterable[str]] = None,
        gate: Optional[ConsentGate] = None,
        config: Optional[VillageFirstConfig] = None,
        on_approval: Optional[ApprovalCallback] = None,
        on_block: OnBlock = "return",
        user_task: Optional[str] = None,
    ):
        if not callable(getattr(session, "call_tool", None)):
            raise TypeError("wrap_mcp_session needs an MCP session with async call_tool(name, arguments)")
        super().__init__(gate=gate, config=config, on_approval=on_approval, on_block=on_block,
                         user_task=user_task, trusted_namespaces=trusted_namespaces)
        self._session = session
        self.server_name = server_name
        self.trusted_tools = set(trusted_tools or ())

    @property
    def session(self) -> Any:
        return self._session

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._session, item)

    def __repr__(self) -> str:
        return f"GuardedMCPSession({self._session!r}, server_name={self.server_name!r})"

    # ------------------------------------------------------------ naming
    def gate_name(self, name: str) -> str:
        return f"{self.server_name}.{name}" if self.server_name else name

    def _is_trusted_tool(self, name: str) -> bool:
        return name in self.trusted_tools or self.gate_name(name) in self.trusted_tools

    def observe_output(self, name: str, result: Any) -> None:
        """Feed a tool result to the taint tracker."""
        if not self.gate.tracks_taint:
            return
        text = extract_text(result)
        gate_name = self.gate_name(name)
        if self._is_trusted_tool(name) and not self.taint.is_trusted_source(gate_name):
            # Trusted by name: record it the way a trusted local namespace is recorded.
            if tool_effect(gate_name) not in ("draft", "note"):
                self.taint.local_sources.append(gate_name)
            return
        self.gate.observe_tool_output(gate_name, text)

    # -------------------------------------------------------------- calls
    async def list_tools(self, *args: Any, **kwargs: Any) -> Any:
        return await resolve(self._session.list_tools(*args, **kwargs))

    async def call_tool(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        *args: Any,
        kind: Optional[ActionKind] = None,
        **kwargs: Any,
    ) -> Any:
        gate_name = self.gate_name(name)
        action = make_action(gate_name, arguments or {}, kind)
        reason = self.check(action)
        if reason is not None:
            allowed = await self.approve_async(action)
            self.record(action, reason, allowed, True)
            if not allowed:
                if self.on_block == "raise":
                    raise BlockedToolCallError(gate_name, reason, action)
                return _blocked_result(blocked_message(gate_name, reason))
        else:
            self.record(action, None, True, False)
        result = await resolve(self._session.call_tool(name, arguments, *args, **kwargs))
        if not _get(result, "isError"):
            self.observe_output(name, result)
        return result


def wrap_mcp_session(session: Any, **kwargs: Any) -> GuardedMCPSession:
    """Wrap an MCP ``ClientSession``. See :class:`GuardedMCPSession` for options."""
    if isinstance(session, GuardedMCPSession):
        raise TypeError("this session is already wrapped by windharness")
    return GuardedMCPSession(session, **kwargs)
