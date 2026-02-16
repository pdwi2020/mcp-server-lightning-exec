"""MCP server for executing Python code on Lightning.ai GPU Studios.

Exposes four tools via the FastMCP API:
- lightning_execute: Run inline Python code on a Lightning Studio machine
- lightning_execute_file: Run a local .py file on Lightning
- lightning_execute_notebook: Run code and collect generated artifacts
- lightning_stop_studio: Stop the current studio to save GPU hours
"""

import base64
import json
import os
import re
import zipfile

from mcp.server.fastmcp import FastMCP

from .lightning_runtime import execute_on_lightning, stop_studio

mcp = FastMCP("lightning-exec")

# ── Cell wrapping / parsing ──────────────────────────────────────────────────

CELL_START = "===CELL_START_{n}==="
CELL_END = "===CELL_END_{n}==="
ARTIFACT_B64_START = "ARTIFACT_BASE64_START"
ARTIFACT_B64_END = "ARTIFACT_BASE64_END"


def _wrap_cells(code: str) -> tuple[str, int]:
    """Wrap code in cell-boundary markers so output can be parsed per-cell."""
    raw_cells = re.split(r"\n{2,}", code.strip())
    cells = [c.strip() for c in raw_cells if c.strip()]
    if not cells:
        cells = [code]

    wrapped_parts = []
    for i, cell in enumerate(cells):
        marker_start = CELL_START.format(n=i)
        marker_end = CELL_END.format(n=i)
        wrapped_parts.append(
            f'print("{marker_start}", flush=True)\n'
            f"{cell}\n"
            f'print("{marker_end}", flush=True)'
        )
    return "\n\n".join(wrapped_parts), len(cells)


def _parse_cell_output(stdout: str, num_cells: int) -> list[dict]:
    """Parse cell outputs from stdout using cell boundary markers."""
    cells = []
    for i in range(num_cells):
        start_marker = CELL_START.format(n=i)
        end_marker = CELL_END.format(n=i)
        pattern = re.escape(start_marker) + r"\n?(.*?)\n?" + re.escape(end_marker)
        match = re.search(pattern, stdout, re.DOTALL)
        cell_stdout = match.group(1).strip() if match else ""
        cells.append(
            {
                "cell_num": i,
                "stdout": cell_stdout,
                "status": "ok" if match else "no_output",
            }
        )
    return cells


def _extract_artifact_b64(stdout: str) -> str | None:
    """Extract base64-encoded artifact zip from stdout."""
    pattern = re.escape(ARTIFACT_B64_START) + r"\n(.*?)\n" + re.escape(ARTIFACT_B64_END)
    match = re.search(pattern, stdout, re.DOTALL)
    return match.group(1).strip() if match else None


# ── Runtime lifecycle helper ─────────────────────────────────────────────────


def _run_on_lightning(code: str, machine: str, timeout: int) -> tuple[str, str, int]:
    """Execute code on Lightning and return (stdout, stderr, exit_code)."""
    return execute_on_lightning(code, machine=machine, timeout=timeout)


# ── Tools ────────────────────────────────────────────────────────────────────


@mcp.tool(
    annotations={
        "title": "Execute Python Code on Lightning.ai GPU",
        "readOnlyHint": False,
        "destructiveHint": False,
    }
)
def lightning_execute(code: str, machine: str = "T4", timeout: int = 300) -> str:
    """Execute Python code on a Lightning.ai GPU Studio runtime.

    Runs code on a selected machine (T4/L4/A10G/A100/CPU), and returns
    structured JSON with per-cell output, errors, stderr, and exit code.

    Args:
        code: Python code to execute on Lightning Studio.
        machine: Machine type. One of: T4, L4, A10G, A100, CPU. Default: "T4".
        timeout: Max execution time in seconds. Default: 300.
    """
    wrapped, num_cells = _wrap_cells(code)
    stdout, stderr, rc = _run_on_lightning(wrapped, machine, timeout)
    cells = _parse_cell_output(stdout, num_cells)
    errors = [c for c in cells if c["status"] != "ok"] if rc != 0 else []
    result = {"cells": cells, "errors": errors, "stderr": stderr, "exit_code": rc}
    return json.dumps(result, indent=2)


@mcp.tool(
    annotations={
        "title": "Execute Python File on Lightning.ai GPU",
        "readOnlyHint": False,
        "destructiveHint": False,
    }
)
def lightning_execute_file(file_path: str, machine: str = "T4", timeout: int = 300) -> str:
    """Execute a local Python file on a Lightning.ai GPU Studio runtime.

    Reads the file contents and sends them for execution on Lightning.

    Args:
        file_path: Path to a local .py file.
        machine: Machine type. One of: T4, L4, A10G, A100, CPU. Default: "T4".
        timeout: Max execution time in seconds. Default: 300.
    """
    file_path = os.path.expanduser(file_path)
    if not os.path.isfile(file_path):
        return json.dumps({"error": f"File not found: {file_path}"}, indent=2)

    try:
        with open(file_path, encoding="utf-8") as file_obj:
            code = file_obj.read()
    except Exception as exc:
        return json.dumps({"error": f"Failed to read file: {exc}"}, indent=2)

    wrapped, num_cells = _wrap_cells(code)
    stdout, stderr, rc = _run_on_lightning(wrapped, machine, timeout)
    cells = _parse_cell_output(stdout, num_cells)
    errors = [c for c in cells if c["status"] != "ok"] if rc != 0 else []
    result = {"cells": cells, "errors": errors, "stderr": stderr, "exit_code": rc}
    return json.dumps(result, indent=2)


@mcp.tool(
    annotations={
        "title": "Execute Code and Download Artifacts from Lightning.ai",
        "readOnlyHint": False,
        "destructiveHint": False,
    }
)
def lightning_execute_notebook(
    code: str, output_dir: str, machine: str = "T4", timeout: int = 300
) -> str:
    """Execute Python code on Lightning and collect generated artifacts.

    Runs the code, then scans the runtime for output files (images, CSVs,
    models, etc.), zips them, and downloads to a local directory.

    Args:
        code: Python code to execute on Lightning Studio.
        output_dir: Local directory to save artifacts zip and extracted files.
        machine: Machine type. One of: T4, L4, A10G, A100, CPU. Default: "T4".
        timeout: Max execution time in seconds. Default: 300.
    """
    output_dir = os.path.expanduser(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    artifact_code = '''

# --- lightning-exec artifact collection ---
import base64, os, zipfile

_artifact_dir = "/tmp/lightning_artifacts"
os.makedirs(_artifact_dir, exist_ok=True)

_scan_dirs = ["/tmp", os.getcwd()]
_skip_prefixes = ["/tmp/lightning_artifacts", "/tmp/."]
_collected = []
for _scan_dir in _scan_dirs:
    if not os.path.isdir(_scan_dir):
        continue
    for _root, _dirs, _files in os.walk(_scan_dir):
        _dirs[:] = [d for d in _dirs if not d.startswith('.')]
        if any(_root.startswith(prefix) for prefix in _skip_prefixes):
            continue
        for _file_name in _files:
            _file_path = os.path.join(_root, _file_name)
            if _file_name.endswith((
                '.png', '.jpg', '.jpeg', '.gif', '.svg', '.csv', '.json', '.txt',
                '.pt', '.pth', '.h5', '.pkl', '.npy', '.npz', '.onnx', '.mp4',
                '.wav', '.mp3', '.pdf'
            )):
                try:
                    if os.path.getsize(_file_path) < 50 * 1024 * 1024:
                        _collected.append(_file_path)
                except OSError:
                    pass

if _collected:
    _zip_path = "/tmp/lightning_artifacts.zip"
    with zipfile.ZipFile(_zip_path, 'w', zipfile.ZIP_DEFLATED) as _zip_file:
        for _file_path in _collected:
            _zip_file.write(_file_path, os.path.basename(_file_path))
    with open(_zip_path, 'rb') as _zip_handle:
        _b64_payload = base64.b64encode(_zip_handle.read()).decode('ascii')
    print("ARTIFACT_BASE64_START")
    print(_b64_payload)
    print("ARTIFACT_BASE64_END")
    print(f"[lightning-exec] Collected {len(_collected)} artifact(s)", flush=True)
else:
    print("[lightning-exec] No artifacts found to collect", flush=True)
'''

    full_code = code + artifact_code
    wrapped, num_cells = _wrap_cells(full_code)
    stdout, stderr, rc = _run_on_lightning(wrapped, machine, timeout)
    cells = _parse_cell_output(stdout, num_cells)
    errors = [c for c in cells if c["status"] != "ok"] if rc != 0 else []

    artifact_files = []
    artifacts_zip_path = None
    b64_data = _extract_artifact_b64(stdout)
    if b64_data:
        try:
            zip_bytes = base64.b64decode(b64_data)
            artifacts_zip_path = os.path.join(output_dir, "lightning_artifacts.zip")
            with open(artifacts_zip_path, "wb") as file_obj:
                file_obj.write(zip_bytes)
            with zipfile.ZipFile(artifacts_zip_path, "r") as zip_obj:
                artifact_files = zip_obj.namelist()
                zip_obj.extractall(output_dir)
        except Exception as exc:
            errors.append({"artifact_error": str(exc)})

    result = {
        "cells": cells,
        "errors": errors,
        "artifacts_zip": artifacts_zip_path,
        "artifact_files": artifact_files,
        "stderr": stderr,
        "exit_code": rc,
    }
    return json.dumps(result, indent=2)


@mcp.tool(
    annotations={
        "title": "Stop Lightning.ai Studio",
        "readOnlyHint": False,
        "destructiveHint": False,
    }
)
def lightning_stop_studio() -> str:
    """Stop the cached Lightning Studio to conserve GPU hours."""
    try:
        stop_studio()
        return json.dumps({"status": "stopped"}, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


# ── Entry point ──────────────────────────────────────────────────────────────


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

