"""Lightning.ai runtime engine — auth, studio lifecycle, execution, cleanup.

Provides an importable API for managing Lightning Studios and executing
Python code remotely on GPU/CPU machines.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import textwrap
import uuid
from typing import Any

# Reuse Studios across tool calls in the same server process.
_STUDIO_CACHE: dict[tuple[str, str], Any] = {}
_ACTIVE_STUDIO_KEY: tuple[str, str] | None = None

MCP_STDOUT_START = "===MCP_STDOUT_START==="
MCP_STDOUT_END = "===MCP_STDOUT_END==="
MCP_STDERR_START = "===MCP_STDERR_START==="
MCP_STDERR_END = "===MCP_STDERR_END==="
MCP_EXIT_CODE = "===MCP_EXIT_CODE==="


def _log(message: str) -> None:
    print(f"[lightning-exec] {message}", file=sys.stderr)


def get_config() -> dict[str, str]:
    """Load required/optional Lightning config from environment variables."""
    user_id = os.getenv("LIGHTNING_USER_ID", "").strip()
    api_key = os.getenv("LIGHTNING_API_KEY", "").strip()

    missing: list[str] = []
    if not user_id:
        missing.append("LIGHTNING_USER_ID")
    if not api_key:
        missing.append("LIGHTNING_API_KEY")
    if missing:
        raise RuntimeError(
            f"[lightning-exec] Missing required environment variable(s): {', '.join(missing)}"
        )

    teamspace = os.getenv("LIGHTNING_TEAMSPACE", "default").strip() or "default"
    studio_name = os.getenv("LIGHTNING_STUDIO_NAME", "mcp-exec").strip() or "mcp-exec"

    # Ensure SDK can read credentials from env.
    os.environ["LIGHTNING_USER_ID"] = user_id
    os.environ["LIGHTNING_API_KEY"] = api_key

    return {
        "user_id": user_id,
        "api_key": api_key,
        "teamspace": teamspace,
        "studio_name": studio_name,
    }


def get_or_create_studio(name: str, teamspace: str):
    """Return a cached Studio or create one if needed."""
    global _ACTIVE_STUDIO_KEY

    key = (teamspace, name)
    cached = _STUDIO_CACHE.get(key)
    if cached is not None:
        _ACTIVE_STUDIO_KEY = key
        return cached

    from lightning_sdk import Studio

    _log(f"Initializing Studio '{name}' in teamspace '{teamspace}'")
    studio = Studio(name, teamspace, create_ok=True)
    _STUDIO_CACHE[key] = studio
    _ACTIVE_STUDIO_KEY = key
    return studio


def _resolve_machine(machine: str):
    """Map string machine name to lightning_sdk.Machine enum."""
    from lightning_sdk import Machine

    requested = (machine or "T4").strip().upper()
    requested = {
        "CPU-4": "CPU",
        "CPU_4": "CPU",
        "CPU4": "CPU",
    }.get(requested, requested)

    candidates = {
        "T4": ["T4"],
        "L4": ["L4"],
        "A10G": ["A10G"],
        "A100": ["A100"],
        "CPU": ["CPU", "CPU_4", "CPU4"],
    }

    if requested not in candidates:
        supported = ", ".join(sorted(candidates.keys()))
        raise RuntimeError(
            f"[lightning-exec] Unsupported machine '{machine}'. Supported values: {supported}"
        )

    for attr in candidates[requested]:
        if hasattr(Machine, attr):
            return getattr(Machine, attr)

    available = ", ".join(sorted(name for name in dir(Machine) if name.isupper()))
    raise RuntimeError(
        "[lightning-exec] Could not map machine "
        f"'{requested}' to lightning_sdk.Machine. Available enum values: {available}"
    )


def _is_already_state_error(error: Exception, *needles: str) -> bool:
    message = str(error).lower()
    return "already" in message and any(needle in message for needle in needles)


def ensure_studio_running(studio, machine) -> None:
    """Start studio and switch to target machine, tolerating already-running states."""
    try:
        studio.start()
    except Exception as exc:
        if _is_already_state_error(exc, "running", "started"):
            _log("Studio already running; reusing existing process.")
        else:
            raise RuntimeError(f"[lightning-exec] Failed to start studio: {exc}") from exc

    try:
        studio.switch_machine(machine)
    except Exception as exc:
        msg = str(exc).lower()
        if _is_already_state_error(exc, "machine") or (
            "same" in msg and "machine" in msg
        ):
            _log("Studio already on requested machine; continuing.")
        else:
            raise RuntimeError(f"[lightning-exec] Failed to switch machine: {exc}") from exc


def _build_wrapper_script(code: str) -> str:
    """Build an execution wrapper that captures stdout/stderr and exit code."""
    escaped_code = json.dumps(code if code is not None else "")
    return textwrap.dedent(
        f"""\
        import contextlib
        import io
        import traceback

        _USER_CODE = {escaped_code}
        _stdout_buffer = io.StringIO()
        _stderr_buffer = io.StringIO()
        _exit_code = 0

        try:
            _exec_globals = {{"__name__": "__main__"}}
            with contextlib.redirect_stdout(_stdout_buffer), contextlib.redirect_stderr(_stderr_buffer):
                exec(compile(_USER_CODE, "<mcp-user-code>", "exec"), _exec_globals, _exec_globals)
        except SystemExit as _sys_exit:
            if isinstance(_sys_exit.code, int):
                _exit_code = _sys_exit.code
            elif _sys_exit.code is None:
                _exit_code = 0
            else:
                _exit_code = 1
                _stderr_buffer.write(str(_sys_exit.code) + "\\n")
        except Exception:
            _exit_code = 1
            _stderr_buffer.write(traceback.format_exc())

        print("{MCP_STDOUT_START}")
        print(_stdout_buffer.getvalue(), end="")
        print("{MCP_STDOUT_END}")
        print("{MCP_STDERR_START}")
        print(_stderr_buffer.getvalue(), end="")
        print("{MCP_STDERR_END}")
        print("{MCP_EXIT_CODE}" + str(_exit_code))
        """
    )


def _build_remote_command(wrapper_script: str, remote_path: str) -> str:
    """Write wrapper script to remote tmp path, execute, and cleanup."""
    quoted_path = shlex.quote(remote_path)
    return "\n".join(
        [
            f"cat <<'MCP_EXEC_PY' > {quoted_path}",
            wrapper_script,
            "MCP_EXEC_PY",
            f"(python3 {quoted_path} || python {quoted_path})",
            f"rm -f {quoted_path}",
        ]
    )


def _extract_between(text: str, start: str, end: str) -> str | None:
    pattern = re.escape(start) + r"\n?(.*?)\n?" + re.escape(end)
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1) if match else None


def _parse_marker_output(raw_output: str) -> tuple[str, str, int] | None:
    stdout = _extract_between(raw_output, MCP_STDOUT_START, MCP_STDOUT_END)
    stderr = _extract_between(raw_output, MCP_STDERR_START, MCP_STDERR_END)
    exit_match = re.search(re.escape(MCP_EXIT_CODE) + r"\s*([+-]?\d+)", raw_output)

    if stdout is None or stderr is None or not exit_match:
        return None

    return stdout.strip("\n"), stderr.strip("\n"), int(exit_match.group(1))


def _coerce_exit_code(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except Exception:
        return None


def _extract_run_streams(run_result: Any) -> tuple[str, str, int | None]:
    """Best-effort extraction of stdout/stderr/return code from SDK run result."""
    if run_result is None:
        return "", "", None

    if isinstance(run_result, str):
        return run_result, "", None

    if isinstance(run_result, (tuple, list)):
        stdout = str(run_result[0]) if len(run_result) > 0 and run_result[0] is not None else ""
        stderr = str(run_result[1]) if len(run_result) > 1 and run_result[1] is not None else ""
        rc = _coerce_exit_code(run_result[2] if len(run_result) > 2 else None)
        return stdout, stderr, rc

    if isinstance(run_result, dict):
        stdout = ""
        for key in ("stdout", "output", "logs", "result", "text"):
            if key in run_result and run_result[key] is not None:
                stdout = str(run_result[key])
                break
        stderr = ""
        for key in ("stderr", "error", "errors"):
            if key in run_result and run_result[key] is not None:
                stderr = str(run_result[key])
                break
        rc = None
        for key in ("exit_code", "returncode", "code", "status_code"):
            if key in run_result and run_result[key] is not None:
                rc = _coerce_exit_code(run_result[key])
                break
        if not stdout:
            stdout = str(run_result)
        return stdout, stderr, rc

    stdout = ""
    for attr in ("stdout", "output", "logs", "result", "text"):
        value = getattr(run_result, attr, None)
        if value is not None:
            stdout = str(value)
            break

    stderr = ""
    for attr in ("stderr", "error"):
        value = getattr(run_result, attr, None)
        if value is not None:
            stderr = str(value)
            break

    rc = None
    for attr in ("exit_code", "returncode", "code", "status_code"):
        value = getattr(run_result, attr, None)
        if value is not None:
            rc = _coerce_exit_code(value)
            break

    if not stdout:
        stdout = str(run_result)

    return stdout, stderr, rc


def _run_studio_command(studio, command: str, timeout: int):
    """Run command via studio.run, supporting SDKs with/without timeout kwarg."""
    try:
        return studio.run(command, timeout=timeout)
    except TypeError:
        return studio.run(command)


def execute_on_lightning(
    code: str, machine: str = "T4", timeout: int = 300
) -> tuple[str, str, int]:
    """Execute Python code on Lightning Studio and return (stdout, stderr, exit_code)."""
    try:
        config = get_config()
        machine_enum = _resolve_machine(machine)
        studio = get_or_create_studio(config["studio_name"], config["teamspace"])
        ensure_studio_running(studio, machine_enum)

        remote_path = f"/tmp/mcp_lightning_exec_{uuid.uuid4().hex}.py"
        wrapper_script = _build_wrapper_script(code)
        command = _build_remote_command(wrapper_script, remote_path)

        _log(
            f"Executing code on studio '{config['studio_name']}' "
            f"(teamspace='{config['teamspace']}', machine='{machine.upper()}')"
        )
        run_result = _run_studio_command(studio, command, timeout)
        raw_stdout, raw_stderr, raw_rc = _extract_run_streams(run_result)

        parsed = _parse_marker_output(raw_stdout)
        if parsed is not None:
            parsed_stdout, parsed_stderr, parsed_rc = parsed
            if raw_stderr.strip():
                parsed_stderr = f"{parsed_stderr}\n{raw_stderr.strip()}".strip()
            return parsed_stdout, parsed_stderr, parsed_rc

        message = "[lightning-exec] Failed to parse wrapper markers from studio output."
        if raw_stderr.strip():
            message = f"{message}\n{raw_stderr.strip()}"
        if raw_rc not in (None, 0):
            message = f"{message}\n[lightning-exec] Studio return code: {raw_rc}"
        return "", message, 1

    except Exception as exc:
        message = str(exc)
        if not message.startswith("[lightning-exec]"):
            message = f"[lightning-exec] {message}"
        return "", message, 1


def stop_studio() -> None:
    """Stop cached studio to conserve GPU hours."""
    if not _STUDIO_CACHE:
        _log("No cached studio to stop.")
        return

    key = _ACTIVE_STUDIO_KEY if _ACTIVE_STUDIO_KEY in _STUDIO_CACHE else next(iter(_STUDIO_CACHE))
    studio = _STUDIO_CACHE[key]

    try:
        studio.stop()
        _log(f"Studio '{key[1]}' stopped.")
    except Exception as exc:
        message = str(exc).lower()
        if "already" in message and "stop" in message:
            _log("Studio already stopped.")
            return
        raise RuntimeError(f"[lightning-exec] Failed to stop studio: {exc}") from exc

