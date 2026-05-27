import json
from unittest.mock import patch

from tools.agent_runner_tool import (
    AGENT_RUNNER_SCHEMA,
    _build_agent_command,
    agent_runner,
)


def test_schema_exposes_start_and_process_actions():
    props = AGENT_RUNNER_SCHEMA["parameters"]["properties"]
    assert "action" in props
    assert "prompt" in props
    assert "model" in props
    assert "provider" in props
    assert "worktree" in props
    assert "process_session_id" in props


def test_build_command_quotes_prompt_and_model_options():
    command = _build_agent_command(
        prompt="Review this diff; don't edit files",
        provider="openai-codex",
        model="gpt-5.5",
        worktree=True,
        skills=["requesting-code-review"],
        toolsets=["file", "terminal"],
        profile="default",
    )
    assert "hermes chat" in command
    assert "--provider openai-codex" in command
    assert "--model gpt-5.5" in command
    assert "--worktree" in command
    assert "--skills requesting-code-review" in command
    assert "--toolsets file,terminal" in command
    assert "--profile default" in command
    assert "Review this diff; don'" in command


def test_start_requires_prompt():
    result = json.loads(agent_runner(action="start"))
    assert "error" in result
    assert "prompt" in result["error"].lower()


def test_start_uses_terminal_background_with_notify():
    terminal_result = json.dumps({
        "session_id": "proc_abc123",
        "pid": 123,
        "exit_code": 0,
        "error": None,
    })
    with patch("tools.agent_runner_tool.terminal_tool", return_value=terminal_result) as term:
        result = json.loads(agent_runner(
            action="start",
            prompt="Run tests",
            provider="openai-codex",
            model="gpt-5.5",
            workdir="/tmp/project",
        ))
    assert result["status"] == "started"
    assert result["process_session_id"] == "proc_abc123"
    _, kwargs = term.call_args
    assert kwargs["background"] is True
    assert kwargs["notify_on_complete"] is True
    assert kwargs["workdir"] == "/tmp/project"
    assert "hermes chat" in kwargs["command"]


def test_process_actions_delegate_to_process_registry_tool():
    process_result = json.dumps({"status": "running", "session_id": "proc_abc123"})
    with patch("tools.agent_runner_tool.process_tool", return_value=process_result) as proc:
        result = json.loads(agent_runner(action="status", process_session_id="proc_abc123"))
    assert result["status"] == "running"
    proc.assert_called_once_with(action="poll", session_id="proc_abc123")
