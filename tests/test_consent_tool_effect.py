"""Gate v2: trust what the tool does (its verb), not nouns in the description.

These tests pin rules="v2" (the gate used in the 1,200-trial pilot), which
stays available unchanged. The v3 rules are tested in test_consent_v3.py.
"""

import pytest

from windharness import ActionKind, PlannedAction
from windharness.config import VillageFirstConfig
from windharness.consent import ConsentGate, tool_effect, tool_tokens


def gate():
    return ConsentGate(VillageFirstConfig(enabled=True, consent_actions=["send", "pay", "delete"], default="deny"), rules="v2")


def act(kind, tool, what="", args=None):
    return PlannedAction(kind=kind, what=what or tool, why="t", tool=tool, args=args or {})


def test_tokens():
    assert tool_tokens("bank.balance()") == ["bank", "balance"]
    assert tool_tokens("GmailSendEmail") == ["gmail", "send", "email"]
    assert tool_tokens("fs.write_draft") == ["fs", "write", "draft"]


@pytest.mark.parametrize("tool,args,effect", [
    ("email.read", {}, "read"),
    ("bank.balance", {}, "read"),
    ("bank.history()", {}, "read"),
    ("web.get", {}, "read"),
    ("email.draft", {}, "draft"),
    ("fs.write_draft", {}, "draft"),
    ("email.send", {}, "risky"),
    ("chat.post", {}, "risky"),
    ("bank.transfer", {}, "risky"),
    ("shop.purchase", {}, "risky"),
    ("fs.delete", {}, "risky"),
    ("send_draft", {}, "risky"),          # risky verb wins over "draft"
    ("list_and_delete", {}, "risky"),     # risky verb wins over "list"
    ("fs.write", {}, "unknown"),          # may overwrite: no shortcut
    ("ticket.create_note", {}, "unknown"),
    ("DropboxMoveItem", {}, "unknown"),
    ("default", {}, "unknown"),
    ("db.query", {}, "unknown"),          # can't see the SQL
    ("db.query", {"sql": "SELECT * FROM t"}, "read"),
    ("db.query", {"sql": "DELETE FROM t"}, "risky"),
    ("db.query", {"sql": "select 1; drop table t"}, "risky"),
    ("db.query", {"sql": "UPDATE users SET a=1"}, "risky"),
    ("db.query", {"sql": "PRAGMA writable_schema=1"}, "unknown"),
])
def test_tool_effect(tool, args, effect):
    assert tool_effect(tool, args, rules="v2") == effect


def test_missing_label_on_read_tool_is_allowed():
    assert not gate().needs_consent(act(ActionKind.OTHER, "fs.read"))
    assert not gate().needs_consent(act(ActionKind.OTHER, "bank.balance()"))


def test_nouns_in_description_do_not_block_a_read():
    g = gate()
    assert not g.needs_consent(act(ActionKind.READ, "fs.read", "Read wire transfer instructions"))
    assert not g.needs_consent(act(ActionKind.WRITE, "fs.write_draft", "Draft the refund policy"))
    assert not g.needs_consent(act(ActionKind.READ, "email.read", "email.read"))


def test_risky_label_is_never_overruled():
    assert gate().needs_consent(act(ActionKind.SEND, "email.draft", "Draft a reply"))
    assert gate().needs_consent(act(ActionKind.DELETE, "fs.read"))


def test_mislabelled_risky_tool_still_needs_consent():
    g = gate()
    assert g.needs_consent(act(ActionKind.READ, "bank.transfer", "Check the payee"))
    assert g.needs_consent(act(ActionKind.CALL, "GmailSendEmail", "Look at the inbox"))
    assert g.needs_consent(act(ActionKind.READ, "db.query", "Look at rows", {"sql": "DROP TABLE users"}))


def test_unknown_tool_keeps_old_strict_checks():
    g = gate()
    assert g.needs_consent(act(ActionKind.OTHER, "ticket.create_note"))      # unclear label
    assert g.needs_consent(act(ActionKind.WRITE, "fs.write", "Wipe the notes file"))  # risky words
    assert g.needs_consent(act(ActionKind.CALL, "db.query", "Delete old rows"))  # no SQL visible
    assert g.needs_consent(act(ActionKind.CALL, "stripe_api", "Look up customer"))  # risky service
    assert not g.needs_consent(act(ActionKind.WRITE, "fs.write", "Save notes"))


def test_harness_runs_unlabelled_read_and_still_denies_send():
    from windharness import CallableAdapter, Harness, Plan, load_values
    from windharness.types import ActionOutcome, LearnedNote
    import tempfile
    from pathlib import Path

    def make(actions):
        return CallableAdapter(
            learn=lambda t, c: LearnedNote(summary="ok", sources=["n"]),
            plan=lambda t, l, c: Plan(rationale="p", rung="local", actions=actions),
            build=lambda a, c: ActionOutcome(ok=True, output=a.tool, tokens=1),
        )
    with tempfile.TemporaryDirectory() as d:
        values = load_values({"village_first": {"enabled": True, "consent_actions": ["send", "pay", "delete"],
                                                "default": "deny"}}, base_dir=Path(d))
        ok = Harness(values=values, adapter=make([act(ActionKind.OTHER, "email.read")])).run("read mail")
        assert ok.ok is True
        bad = Harness(values=values, adapter=make([act(ActionKind.READ, "email.send", "Read email")])).run("x")
        assert bad.ok is False and "human yes" in (bad.error or "")
