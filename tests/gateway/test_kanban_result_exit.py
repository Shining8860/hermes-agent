"""Canonical Kanban receipts retain the shared one-shot outcome semantics."""
import json
import os
from types import SimpleNamespace

import pytest

from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing


def _bound_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    kb.init_db()
    path = kb.kanban_db_path()
    with connect_closing(path) as conn:
        task_id = kb.create_task(conn, title="private fixture", assignee="default")
        task = kb.claim_task(conn, task_id, claimer="private-host:owner")
        assert task is not None
        context = {"db": str(path), "task_id": task_id,
                   "run_id": task.current_run_id, "claim_lock": task.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, "worker_bound",
                             {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
    return path, context


@pytest.mark.parametrize(
    "result, expected",
    [
        ({"completed": True}, 0),
        ({"failed": True}, 1),
        ({"partial": True}, 1),
        ({"completed": False}, 1),
        ({"interrupted": True}, 130),
        (None, 1),
        *[({"failed": True, "failure_reason": reason}, kb.KANBAN_RATE_LIMIT_EXIT_CODE)
          for reason in ("rate_limit", "upstream_rate_limit", "billing", "overloaded", "server_error", "timeout")],
        *[({"failed": True, "failure_reason": reason}, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE)
          for reason in ("auth", "auth_permanent", "model_not_found", "ssl_cert_verification", "upstream_blocked")],
    ],
)
def test_managed_result_persists_exact_worker_exit(tmp_path, monkeypatch, result, expected):
    path, context = _bound_claim(tmp_path, monkeypatch)
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_args: result)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    assert session_kanban.run_worker_turns(SimpleNamespace(), frame, []) is result
    assert session_kanban.worker_exit_code(path, context) == expected
    assert session_kanban.worker_exit_code(path, context | {"claim_lock": "foreign"}) == 1


def _credential_failures():
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_constants import CODEX_RATE_LIMITED_CODE
    wrapped = RuntimeError("agent init failed")
    wrapped.__cause__ = AuthError("refresh revoked", provider="nous", relogin_required=True)
    return [
        (AuthError("quota", provider="openai-codex", code=CODEX_RATE_LIMITED_CODE), kb.KANBAN_RATE_LIMIT_EXIT_CODE),
        (AuthError("relogin", provider="nous", relogin_required=True), kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE),
        (wrapped, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE),
        (RuntimeError("unknown startup failure"), 1),
    ]


@pytest.mark.parametrize("error, expected", _credential_failures())
def test_managed_start_failure_books_the_one_shot_credential_exit(tmp_path, monkeypatch, error, expected):
    """Credentials that fail before any turn (agent construction) keep the one-shot CLI's mapping:
    a quota wall is EX_TEMPFAIL, an explicit re-login is EX_CONFIG, anything else stays 1."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.record_start_failure(frame, error)
    assert session_kanban.worker_exit_code(path, context) == expected


def test_managed_result_redacts_the_reply_the_worker_log_quotes(tmp_path, monkeypatch):
    """The submitter prints ``last_output`` into the durable worker log (#63594): a secret the
    final reply quotes must be masked before it is booked, like comments and summaries."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    monkeypatch.setattr(session_kanban, "_run_task_turns",
                        lambda *_args: {"completed": True, "final_response": f"token is {secret}"})
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.run_worker_turns(SimpleNamespace(), frame, [])

    output = session_kanban.worker_result(path, context)["last_output"]
    assert output.startswith("token is ")
    assert secret not in output



_PEM_LINE = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7Zq1W3e"
_PEM = "-----BEGIN PRIVATE KEY-----\n" + "\n".join([_PEM_LINE] * 12) + "\n-----END PRIVATE KEY-----"
_TOKEN_TAIL = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


@pytest.mark.parametrize("reply, leaked", [
    # 500-char tail starts inside the PEM body: the BEGIN header is cut off.
    ("intro " * 100 + "key:\n" + _PEM, _PEM_LINE),
    # 500-char tail starts inside the token: the ghp_ prefix is cut off.
    ("intro " * 100 + "token ghp_" + _TOKEN_TAIL + " " + "z" * (500 - len(_TOKEN_TAIL) + 4), _TOKEN_TAIL[6:]),
], ids=["pem-header-cut", "token-prefix-cut"])
def test_managed_result_redacts_secrets_straddling_the_tail_cut(tmp_path, monkeypatch, reply, leaked):
    """The booked reply keeps only its last 500 chars; a secret cut by that tail must be masked
    in full first, else its remainder no longer looks like a secret to the redactor (#63594)."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    assert leaked in reply[-500:]
    monkeypatch.setattr(session_kanban, "_run_task_turns",
                        lambda *_args: {"completed": True, "final_response": reply})
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.run_worker_turns(SimpleNamespace(), frame, [])

    output = session_kanban.worker_result(path, context)["last_output"]
    assert len(output) <= 500
    assert leaked not in output


def _agent_with_chain():
    chain = [{"provider": "deepseek", "model": "deepseek-flash"}]
    return SimpleNamespace(_fallback_chain=list(chain), _fallback_model=chain[0], _fallback_index=0)


def test_kanban_worker_runs_without_fallback_chain(tmp_path, monkeypatch):
    """HermesOps: a claimed card must hit the primary's quota wall, not finish on the fallback."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    seen = {}

    def fake_turns(agent, *_args):
        seen["chain"], seen["model"] = list(agent._fallback_chain), agent._fallback_model
        return {"failed": True, "failure_reason": "rate_limit"}

    monkeypatch.setattr(session_kanban, "_run_task_turns", fake_turns)
    frame = {"policy": {"kanban_json": json.dumps(context)}}
    session_kanban.run_worker_turns(_agent_with_chain(), frame, [])

    assert seen == {"chain": [], "model": None}
    assert session_kanban.worker_exit_code(path, context) == kb.KANBAN_RATE_LIMIT_EXIT_CODE


def test_non_kanban_managed_turn_keeps_fallback_chain(monkeypatch):
    """Chat/gateway turns through the managed worker keep the profile's fallback chain."""
    agent = _agent_with_chain()
    seen = {}

    def run_conversation(_text, **_kwargs):
        seen["chain"] = list(agent._fallback_chain)
        return {"completed": True}

    agent.run_conversation = run_conversation
    monkeypatch.setattr("gateway.session_display.worker_display_kwargs", dict)
    session_kanban._run_worker_turns(agent, {"policy": {}, "text": "hi"}, [])

    assert seen["chain"] == [{"provider": "deepseek", "model": "deepseek-flash"}]
