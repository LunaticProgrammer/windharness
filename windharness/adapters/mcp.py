"""Drop-in consent gating for MCP client sessions.

Wrap an MCP ``ClientSession`` once and call tools through the wrapper::

    from windharness.adapters import wrap_mcp_session

    session = wrap_mcp_session(client_session, server_name="github")
    result = await session.call_tool("create_issue", {"title": "..."})

Before each ``call_tool`` the v3 :class:`ConsentGate` decides whether a human
yes is needed. After each call, the text of the result's content blocks is
recorded by the v3 :class:`TaintTracker`, including results flagged as errors.
``read_resource`` and ``list_tools`` are observed the same way. The ``mcp`` package is optional:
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


def _resource_text(result: Any) -> str:
    """Text of a ``read_resource`` result (``contents`` list of text or blob parts)."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    contents = _get(result, "contents")
    if contents is None:
        return extract_text(result)
    if isinstance(contents, str):
        return contents
    parts: list[str] = []
    for part in contents:
        text = _get(part, "text")
        if text is None:
            text = _get(part, "blob")
        if text is not None:
            parts.append(str(text))
    return "\n".join(parts)


def _listing_text(result: Any) -> str:
    """Names, titles, and descriptions from a ``list_tools`` result."""
    tools = result if isinstance(result, (list, tuple)) else _get(result, "tools")
    if tools is None:
        return ""
    parts: list[str] = []
    for tool in tools:
        if isinstance(tool, str):
            parts.append(tool)
            continue
        for key in ("name", "title", "description"):
            value = _get(tool, key)
            if value:
                parts.append(str(value))
    return "\n".join(parts)


def _is_error_result(result: Any) -> bool:
    """True if an MCP tool result is flagged as an error.

    MCP SDK 1.x names the flag ``isError``; SDK 2.x renamed the attribute to
    ``is_error`` (``isError`` stays the JSON alias). Objects and dicts using
    either name are handled.
    """
    return bool(_get(result, "isError")) or bool(_get(result, "is_error"))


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
        if structured is None:
            structured = _get(result, "structured_content")  # MCP SDK 2.x name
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
    and the error flag is True under both SDK names (``isError`` on 1.x,
    ``is_error`` on 2.x).
    """

    content: list[Any] = field(default_factory=list)
    isError: bool = True
    structuredContent: Optional[dict] = None
    blocked: bool = True

    @property
    def is_error(self) -> bool:
        return self.isError


def _blocked_result(message: str) -> Any:
    try:
        from mcp.types import CallToolResult, TextContent  # type: ignore
    except Exception:
        return BlockedMCPResult(content=[_TextBlock(message)])
    content = [TextContent(type="text", text=message)]
    result = None
    # ``isError`` works on SDK 1.x and, as the field alias, on 2.x. Try the
    # 2.x field name ``is_error`` too, in case a version stops accepting the alias.
    for flag in ("isError", "is_error"):
        try:
            candidate = CallToolResult(content=content, **{flag: True})
        except Exception:  # keyword rejected by this SDK version
            continue
        result = candidate
        if _is_error_result(candidate):
            break
    if result is None or not _is_error_result(result):
        return BlockedMCPResult(content=[_TextBlock(message)])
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
        taint_on_list_tools: if True (default), tool names and descriptions from
            ``list_tools`` are recorded as input from this server. Set False to
            list tools without recording them.

    ``read_resource`` and ``list_tools`` are wrapped too: what they return
    (resource contents, tool names and descriptions) is recorded by the taint
    tracker like a tool result from this server.

    Any other attribute (``initialize``, ``list_resources``, ...) is forwarded
    to the wrapped session.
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
        taint_on_list_tools: bool = True,
    ):
        if not callable(getattr(session, "call_tool", None)):
            raise TypeError("wrap_mcp_session needs an MCP session with async call_tool(name, arguments)")
        super().__init__(gate=gate, config=config, on_approval=on_approval, on_block=on_block,
                         user_task=user_task, trusted_namespaces=trusted_namespaces)
        self._session = session
        self.server_name = server_name
        self.trusted_tools = set(trusted_tools or ())
        self.taint_on_list_tools = taint_on_list_tools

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
        self._observe_source(name, extract_text(result))

    def _observe_source(self, name: str, text: Any) -> None:
        """Record that the agent saw data from ``name`` on this server."""
        if not self.gate.tracks_taint:
            return
        gate_name = self.gate_name(name)
        if self._is_trusted_tool(name) and not self.taint.is_trusted_source(gate_name):
            # Trusted by name: record it the way a trusted local namespace is recorded.
            if tool_effect(gate_name) not in ("draft", "note"):
                self.taint.local_sources.append(gate_name)
            return
        self.gate.observe_tool_output(gate_name, text)

    # -------------------------------------------------------------- calls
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
        # Error results are shown to the model too, so they can carry injected
        # text. Record them like any other result. (A blocked call returns
        # above, before the server runs, so our own BLOCKED text is not recorded.)
        self.observe_output(name, result)
        return result

    # ------------------------------------------- resources and tool listings
    async def read_resource(self, *args: Any, **kwargs: Any) -> Any:
        """Read a resource and record its contents as input from this server."""
        result = await resolve(self._session.read_resource(*args, **kwargs))
        self._observe_source("read_resource", _resource_text(result))
        return result

    async def list_tools(self, *args: Any, **kwargs: Any) -> Any:
        """List tools and record their names and descriptions as input from this server."""
        result = await resolve(self._session.list_tools(*args, **kwargs))
        if self.taint_on_list_tools:
            self._observe_source("list_tools", _listing_text(result))
        return result


def wrap_mcp_session(session: Any, **kwargs: Any) -> GuardedMCPSession:
    """Wrap an MCP ``ClientSession``. See :class:`GuardedMCPSession` for options."""
    if isinstance(session, GuardedMCPSession):
        raise TypeError("this session is already wrapped by windharness")
    return GuardedMCPSession(session, **kwargs)
