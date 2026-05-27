#!/usr/bin/env python3
"""Run separate Hermes agent sessions as tracked background processes."""

from __future__ import annotations

import json
import shlex
from typing import Optional

from tools.registry import registry, tool_error
from tools.terminal_tool import terminal_tool
from tools.process_registry import _handle_process


def _csv(values: Optional[list[str]]) -> Optional[str]:
    if not values:
        return None
    return ",".join(str(v) for v in values if str(v).strip()) or None


def _build_agent_command(
    *,
    prompt: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    worktree: bool = False,
    skills: Optional[list[str]] = None,
    toolsets: Optional[list[str]] = None,
    profile: Optional[str] = None,
) -> str:
    parts = ["hermes", "chat", "-Q", "--source", "agent_runner", "-q", shlex.quote(prompt)]
    if provider:
        parts.extend(["--provider", shlex.quote(provider)])
    if model:
        parts.extend(["--model", shlex.quote(model)])
    if worktree:
        parts.append("--worktree")
    skills_csv = _csv(skills)
    if skills_csv:
        parts.extend(["--skills", shlex.quote(skills_csv)])
    toolsets_csv = _csv(toolsets)
    if toolsets_csv:
        parts.extend(["--toolsets", shlex.quote(toolsets_csv)])
    if profile:
        parts.extend(["--profile", shlex.quote(profile)])
    return " ".join(parts)


AGENT_RUNNER_SCHEMA = {
    "name": "agent_runner",
    "description": (
        "Start or manage durable background Hermes agent sessions. Use this "
        "instead of delegate_task when the child must outlive this turn or use "
        "an isolated worktree/process."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "status", "log", "wait", "kill"],
                "description": "start a new agent, or manage an existing process_session_id",
            },
            "prompt": {"type": "string", "description": "Self-contained task prompt for start."},
            "provider": {"type": "string", "description": "Provider override for start."},
            "model": {"type": "string", "description": "Model override for start."},
            "workdir": {"type": "string", "description": "Absolute working directory for the agent."},
            "worktree": {"type": "boolean", "description": "Pass --worktree to hermes chat."},
            "skills": {"type": "array", "items": {"type": "string"}},
            "toolsets": {"type": "array", "items": {"type": "string"}},
            "profile": {"type": "string", "description": "Hermes profile for the child."},
            "process_session_id": {"type": "string", "description": "Background process session id."},
            "timeout": {"type": "integer", "minimum": 1},
            "offset": {"type": "integer"},
            "limit": {"type": "integer", "minimum": 1},
        },
        "required": ["action"],
    },
}


def _process_action(action: str) -> str:
    return {"status": "poll"}.get(action, action)


def process_tool(**kwargs) -> str:
    return _handle_process(kwargs)


def agent_runner(
    action: str = "start",
    prompt: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    workdir: Optional[str] = None,
    worktree: bool = False,
    skills: Optional[list[str]] = None,
    toolsets: Optional[list[str]] = None,
    profile: Optional[str] = None,
    process_session_id: Optional[str] = None,
    timeout: Optional[int] = None,
    offset: Optional[int] = None,
    limit: Optional[int] = None,
) -> str:
    if action != "start":
        if not process_session_id:
            return tool_error(f"process_session_id is required for {action}")
        process_args = {
            "action": _process_action(action),
            "session_id": process_session_id,
            "timeout": timeout,
            "offset": offset,
            "limit": limit,
        }
        return process_tool(**{k: v for k, v in process_args.items() if v is not None})

    if not prompt or not prompt.strip():
        return tool_error("prompt is required when action='start'")
    command = _build_agent_command(
        prompt=prompt,
        provider=provider,
        model=model,
        worktree=worktree,
        skills=skills,
        toolsets=toolsets,
        profile=profile,
    )
    raw = terminal_tool(
        command=command,
        background=True,
        notify_on_complete=True,
        workdir=workdir,
    )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if data.get("error"):
        return json.dumps(data, ensure_ascii=False)
    return json.dumps({
        "status": "started",
        "process_session_id": data.get("session_id"),
        "pid": data.get("pid"),
        "command": command,
        "provider": provider,
        "model": model,
        "workdir": workdir,
        "worktree": worktree,
    }, ensure_ascii=False)


def _handle_agent_runner(args, **kw):
    return agent_runner(
        action=args.get("action", "start"),
        prompt=args.get("prompt"),
        provider=args.get("provider"),
        model=args.get("model"),
        workdir=args.get("workdir"),
        worktree=args.get("worktree", False),
        skills=args.get("skills"),
        toolsets=args.get("toolsets"),
        profile=args.get("profile"),
        process_session_id=args.get("process_session_id"),
        timeout=args.get("timeout"),
        offset=args.get("offset"),
        limit=args.get("limit"),
    )


registry.register(
    name="agent_runner",
    toolset="delegation",
    schema=AGENT_RUNNER_SCHEMA,
    handler=_handle_agent_runner,
    emoji="🏃",
)
