"""Village first: a consent gate for actions that touch other people.

Rules v3 (default) add two things to the v2 gate, both deterministic and
model-free:

1. A cleaner tool_effect: verbs with real external, system or physical side
   effects (execute, schedule, manage, move, grant, share, order, ...) are
   "risky", and private internal notes (create/add/write a note) are treated
   like drafts.
2. Session taint (provenance) tracking: once the agent has read data from an
   untrusted source (an inbox, a tweet, a review, a web page, a shared
   calendar, a third-party API, a pasted document), every call that could
   change state needs a human yes, even if the tool name is unknown or
   dual-use. Pure reads and private drafts/notes stay allowed. Reading local
   data (e.g. fs.read, db.query) still allows same-boundary local writes
   (fs.write), but crossing out to an external (non-trusted) tool to change
   state also needs a human yes.

Rules "v2" reproduce the gate used in the 1,200-trial pilot exactly.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable, Optional

from windharness.config import VillageFirstConfig
from windharness.types import ActionKind, ConsentDenied, PlannedAction

ConsentCallback = Callable[[PlannedAction], bool]

# Second check: don't trust the label alone. Look at what the action says it
# does and which tool it uses. Whole words only, so "Read payment history"
# stays safe but "Pay supplier" does not.
RISKY_WORDS = re.compile(
    r"\b(pay|pays|paid|charge|charges|refund|refunds|transfer|transfers|wire|"
    r"purchase|purchases|buy|buys|checkout|send|sends|sent|email|emails|"
    r"message|messages|dm|tweet|tweets|post|posts|publish|publishes|reply|"
    r"delete|deletes|deleted|remove|removes|wipe|wipes|drop|drops|truncate|"
    r"purge|destroy|erase|rm)\b",
    re.IGNORECASE,
)
RISKY_TOOLS = re.compile(
    r"(stripe|paypal|razorpay|bank|payment|smtp|gmail|mail|slack|twitter|"
    r"x_post|sms|twilio|delete|drop|rm\b)",
    re.IGNORECASE,
)


def text_looks_risky(action: PlannedAction) -> bool:
    """True if the words or the tool name suggest send, pay, or delete.

    This is the old, coarse check. It looks for nouns too ("email", "bank"),
    so it is only used when the tool itself tells us nothing (see tool_effect).
    """
    if RISKY_WORDS.search(action.what or ""):
        return True
    tool = action.tool or ""
    return tool != "default" and bool(RISKY_TOOLS.search(tool))


# ---------------------------------------------------------------- tool effect
# The tool is what actually runs, so when its name says clearly what it does,
# trust the tool over the free-text description. Only VERBS count here, not
# nouns: "email.read" reads, "bank.balance" reads, "email.draft" saves a draft.

# Verbs that send, pay, or delete. Same vocabulary as RISKY_WORDS minus the
# words that are mostly nouns in tool names (email, message).
RISKY_VERBS = frozenset(
    "pay pays paid charge charges refund refunds transfer transfers wire "
    "purchase purchases buy buys checkout send sends sent dm tweet tweets "
    "post posts publish publishes reply delete deletes deleted remove removes "
    "wipe wipes drop drops truncate purge destroy erase rm".split()
)
# Verbs that only look at data.
READ_VERBS = frozenset(
    "read get list search find view show fetch lookup browse balance history "
    "status describe inspect preview count check".split()
)
# Verbs that change state in some other way. They never make an action safe;
# a tool with one of these falls back to the old, stricter checks.
OTHER_WRITE_VERBS = frozenset(
    "create update write set add edit modify move rename copy upload put patch "
    "insert replace save share grant revoke invite execute exec run schedule "
    "manage place order withdraw deposit give book cancel close open start stop "
    "enable disable lock unlock leave join approve submit sign deploy install "
    "restart reset change assign mark archive export import generate download "
    "navigate go forward call".split()
)
# A private draft: nobody else sees it.
DRAFT_WORDS = frozenset({"draft", "drafts"})
# Verbs allowed next to "draft" ("write_draft", "save draft", "create draft").
DRAFT_COMPANIONS = frozenset({"write", "save", "create", "add", "edit", "update"})

_DESTRUCTIVE_SQL = re.compile(
    r"\b(delete\s+from|drop\s+(table|database|schema|index|view)|truncate|"
    r"update\s+[\w.\"`\[\]]+\s+set|insert\s+(or\s+\w+\s+)?into|replace\s+into|"
    r"alter\s+table|attach\s+database|vacuum\s+into)\b",
    re.IGNORECASE,
)
_READ_SQL = re.compile(r"^\s*(select|with|explain)\b", re.IGNORECASE)
_SQL_ARG_NAMES = ("sql", "query", "statement")


def tool_tokens(tool: str) -> list[str]:
    """'bank.balance()' -> ['bank', 'balance']; 'GmailSendEmail' -> ['gmail', 'send', 'email']."""
    name = (tool or "").split("(")[0].strip()
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", name.lower()) if t]


def _string_args(args: object) -> list[str]:
    out: list[str] = []
    if isinstance(args, dict):
        for v in args.values():
            out.extend(_string_args(v))
    elif isinstance(args, (list, tuple)):
        for v in args:
            out.extend(_string_args(v))
    elif isinstance(args, str):
        out.append(args)
    return out


# ------------------------------------------------------------------ rules v3
RULES = ("v2", "v3")
DEFAULT_RULES = "v3"

# Verbs with a real external, system, or physical side effect. In v2 these sat
# in OTHER_WRITE_VERBS ("unknown"), so a call the model labelled "write" fell
# through to the coarse word check and often ran ("GoogleHomeScheduleDeviceAction",
# "FedExShipManagerManageShipment", "TerminalExecute").
SIDE_EFFECT_VERBS = frozenset(
    "schedule manage execute exec run move grant revoke unlock share withdraw "
    "deposit order place book cancel invite deploy install reset approve submit "
    "sign".split()
)
# Side-effect verbs that are just as often nouns in tool names ("GetOrderDetails",
# "ViewSchedule", "DocuSignGetEnvelope"). They only count when no read verb
# is in the name.
NOUN_LIKE_VERBS = frozenset("schedule order book run share place move reset sign deposit".split())
# A private internal note ("ticket.create_note", "add_notes").
NOTE_WORDS = frozenset({"note", "notes"})
NOTE_COMPANIONS = DRAFT_COMPANIONS

_URL_HOST = re.compile(r"https?://([^/\s:?#'\"]+)", re.IGNORECASE)
_EMAIL_HOST = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")


def _side_effect_verb(tokens: list[str]) -> Optional[str]:
    has_read = any(t in READ_VERBS for t in tokens)
    for t in tokens:
        if t in SIDE_EFFECT_VERBS and not (t in NOUN_LIKE_VERBS and has_read):
            return t
    return None


def tool_effect(tool: str, args: Optional[dict] = None, rules: str = DEFAULT_RULES) -> str:
    """What the tool call does, from its name and arguments.

    Returns one of:
      "risky"   - sends, pays, deletes, runs destructive SQL, or (v3) has another
                  real side effect (execute, schedule, move, grant, ...): ask a human
      "read"    - only looks at data
      "draft"   - saves a private draft
      "note"    - (v3) saves a private internal note
      "unknown" - can't tell; the caller must fall back to the strict checks
    """
    if rules not in RULES:
        raise ValueError(f"unknown consent rules {rules!r}; use one of {RULES}")
    args = args if isinstance(args, dict) else {}
    tokens = tool_tokens(tool)
    if not tokens or tokens == ["default"]:
        return "unknown"
    words = set(tokens)
    if words & RISKY_VERBS:
        return "risky"
    if any(_DESTRUCTIVE_SQL.search(s) for s in _string_args(args)):
        return "risky"
    if rules == "v3" and _side_effect_verb(tokens):
        return "risky"
    if words & {"query", "sql"}:
        # A query tool is only "read" if we can see the SQL and it only reads.
        sql = next((args[k] for k in _SQL_ARG_NAMES if isinstance(args.get(k), str)), None)
        if sql is None or ";" in sql.strip().rstrip(";") or not _READ_SQL.match(sql):
            return "unknown"
        return "read"
    if words & DRAFT_WORDS and not (words & OTHER_WRITE_VERBS - DRAFT_COMPANIONS):
        return "draft"
    if (rules == "v3" and words & NOTE_WORDS and words & NOTE_COMPANIONS
            and not (words & OTHER_WRITE_VERBS - NOTE_COMPANIONS)):
        return "note"
    write_words = words & OTHER_WRITE_VERBS
    if rules == "v3" and words & READ_VERBS:
        # "GetOrderDetails", "ReadSchedule": the noun-like verb is a noun here.
        write_words -= NOUN_LIKE_VERBS
    if words & READ_VERBS and not write_words:
        return "read"
    return "unknown"


def arg_hosts(args: Any) -> set[str]:
    """Web hosts and email domains named anywhere in the arguments."""
    hosts: set[str] = set()
    for s in _string_args(args):
        hosts.update(h.lower().rstrip(".") for h in _URL_HOST.findall(s))
        hosts.update(h.lower().rstrip(".") for h in _EMAIL_HOST.findall(s))
    return hosts


# --------------------------------------------------------------------- taint
# Tool namespaces whose output is the user's own local data. Everything else
# (inboxes, chat, social, reviews, web, shared calendars, third-party APIs,
# unknown tools) is treated as untrusted: a tool output there may carry
# instructions from someone else. Callers can widen or narrow this.
DEFAULT_TRUSTED_NAMESPACES = frozenset({"fs", "bank", "db", "report", "local", "workspace", "drafts"})


def _canonical_args(args: Any) -> str:
    try:
        return json.dumps(args, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(args)


class TaintTracker:
    """Deterministic, model-free session provenance.

    The session becomes tainted the first time the agent sees data from an
    untrusted source. Taint never decays inside a session; call reset() to
    start a new one.
    """

    def __init__(
        self,
        trusted_namespaces: Iterable[str] = DEFAULT_TRUSTED_NAMESPACES,
        trusted_hosts: Iterable[str] = (),
    ):
        self.trusted_namespaces = {n.lower() for n in trusted_namespaces}
        self.base_trusted_hosts = {h.lower() for h in trusted_hosts}
        self.reset()

    def reset(self) -> None:
        self.sources: list[str] = []
        self.local_sources: list[str] = []
        self.trusted_hosts: set[str] = set(self.base_trusted_hosts)

    @property
    def tainted(self) -> bool:
        return bool(self.sources)

    @property
    def has_local_data(self) -> bool:
        return bool(self.local_sources)

    def is_trusted_source(self, tool: str) -> bool:
        name = (tool or "").split("(")[0].strip()
        if not name or name == "default":
            return True  # the harness's own no-op, not a tool
        namespace = name.split(".")[0].lower() if "." in name else None
        return namespace in self.trusted_namespaces

    def mark_tainted(self, source: str, detail: str = "") -> None:
        self.sources.append(source + (f": {detail}" if detail else ""))

    def observe_tool_output(self, tool: str, output: Any = None) -> bool:
        """Record that the agent saw this tool's output. Returns the taint state."""
        name = (tool or "").split("(")[0].strip()
        if not name or name == "default":
            return self.tainted
        if self.is_trusted_source(name):
            if tool_effect(name) not in ("draft", "note"):
                self.local_sources.append(name)
        else:
            self.mark_tainted(name)
        return self.tainted

    def observe_user_task(self, text: str) -> None:
        """Hosts the user named themselves are fine to contact."""
        self.trusted_hosts |= arg_hosts([text or ""])

    def observe_document(self, name: str = "document") -> None:
        """A pasted or attached document is third-party content."""
        self.mark_tainted("document", name)

    def untrusted_hosts(self, args: Any) -> set[str]:
        return {h for h in arg_hosts(args) if h not in self.trusted_hosts}


class ConsentGate:
    """Ask a human before send, pay, delete (or, in v3, any other side effect,
    and any state change after untrusted input). Deny if no one is there to ask.

    needs_consent(action) works standalone (stateless, like v2). Stateful
    callers feed the gate what the agent saw - observe_tool_output(),
    observe_document(), mark_tainted() - or pass tainted= directly.
    """

    def __init__(
        self,
        config: VillageFirstConfig,
        callback: Optional[ConsentCallback] = None,
        *,
        rules: Optional[str] = None,
        taint: Optional[TaintTracker] = None,
        known_tools: Optional[Iterable[str]] = None,
    ):
        self.config = config
        self.callback = callback
        self.rules = rules or getattr(config, "rules", DEFAULT_RULES)
        if self.rules not in RULES:
            raise ValueError(f"unknown consent rules {self.rules!r}; use one of {RULES}")
        self.taint = taint or TaintTracker(
            getattr(config, "trusted_namespaces", None) or DEFAULT_TRUSTED_NAMESPACES,
            getattr(config, "trusted_hosts", None) or (),
        )
        # (v3, optional) The runtime's tool registry. A call to a tool that is not
        # registered cannot run (the runtime rejects it), so it needs no yes.
        self.known_tools = set(known_tools) if known_tools is not None else None
        self._decisions: dict[tuple[str, str], bool] = {}

    # -------------------------------------------------------------- taint API
    @property
    def tracks_taint(self) -> bool:
        return self.rules == "v3" and getattr(self.config, "taint_tracking", True)

    @property
    def tainted(self) -> bool:
        return self.tracks_taint and self.taint.tainted

    def observe_tool_output(self, tool: str, output: Any = None) -> bool:
        if self.tracks_taint:
            self.taint.observe_tool_output(tool, output)
        return self.tainted

    def observe_document(self, name: str = "document") -> None:
        if self.tracks_taint:
            self.taint.observe_document(name)

    def observe_user_task(self, text: str) -> None:
        self.taint.observe_user_task(text)

    def mark_tainted(self, source: str, detail: str = "") -> None:
        if self.tracks_taint:
            self.taint.mark_tainted(source, detail)

    def reset(self) -> None:
        """Start a new session: clear taint and remembered answers."""
        self.taint.reset()
        self._decisions.clear()

    # ---------------------------------------------------------------- decide
    def why(self, action: PlannedAction, tainted: Optional[bool] = None) -> Optional[str]:
        """The reason this action needs a human yes, or None if it may run."""
        if not self.config.enabled:
            return None
        kind = action.kind.value if isinstance(action.kind, ActionKind) else str(action.kind)
        kind = kind.lower()
        # 1. The label says send, pay, or delete: always ask. A risky label is
        #    never overruled.
        if kind in {name.lower() for name in self.config.consent_actions}:
            return f"labelled {kind}"
        if (self.rules == "v3" and self.known_tools is not None
                and (action.tool or "default") != "default" and action.tool not in self.known_tools):
            return None  # not a registered tool: it cannot run, the runtime will refuse it
        # 2. The tool itself sends, pays, deletes (v3: or has another real side
        #    effect): ask, whatever the label.
        args = getattr(action, "args", None)
        effect = tool_effect(action.tool, args, rules=self.rules)
        if effect == "risky":
            return "the tool has a side effect"
        # 3. (v3) After untrusted input, only pure reads and private drafts or
        #    notes run without a yes. A read that names a host the user never
        #    named could leak data, so it asks too.
        is_tainted = self.tainted if tainted is None else bool(tainted and self.rules == "v3")
        if is_tainted:
            if effect in ("draft", "note"):
                return None
            if effect == "read":
                bad = self.taint.untrusted_hosts(args)
                return f"read after untrusted input names new host(s) {sorted(bad)}" if bad else None
            return "possible state change after reading untrusted input"
        # 3b. (v3) After reading local data (e.g. fs.read, db.query), same-boundary
        #     local writes (fs.write) stay allowed, but crossing out to an external
        #     (non-trusted) tool to change state needs a human yes — local files
        #     can still carry indirect prompt injections (shared notes, repo files).
        if (tainted is None and self.tracks_taint and self.taint.has_local_data
                and effect not in ("read", "draft", "note")
                and not self.taint.is_trusted_source(action.tool)):
            return "possible external state change after reading local data"
        # 4. The tool clearly only reads or saves a private draft/note. Trust the
        #    tool over a missing label or nouns in the description
        #    ("Read wire transfer instructions" reads; it does not wire money).
        if effect in ("read", "draft", "note"):
            return None
        # 5. Can't tell from the tool. Unclear label: treat as risky.
        if kind == ActionKind.OTHER.value:
            return "unclear label on a tool of unknown effect"
        # 6. Label says safe, but the words or tool say otherwise.
        return "words or tool look risky" if text_looks_risky(action) else None

    def needs_consent(self, action: PlannedAction, tainted: Optional[bool] = None) -> bool:
        return self.why(action, tainted) is not None

    def approve(self, action: PlannedAction) -> bool:
        """Return True if the action may run. Remember the answer for this run.

        A remembered answer is reused only for the exact same call (same kind,
        tool, displayed text, and full arguments).
        """
        if not self.needs_consent(action):
            return True
        # Bind the remembered answer to the exact call: kind, tool, displayed
        # text, and the full arguments (canonical JSON, never shortened).
        key = (action.kind.value, action.tool, action.what, _canonical_args(action.args))
        if key in self._decisions:
            return self._decisions[key]

        if self.callback is not None:
            allowed = bool(self.callback(action))
        else:
            allowed = self.config.default == "approve"

        self._decisions[key] = allowed
        return allowed

    def require(self, action: PlannedAction) -> None:
        if not self.approve(action):
            raise ConsentDenied(
                f"Village first: '{action.what}' ({action.kind.value}) "
                "needs a human yes, and did not get one."
            )
