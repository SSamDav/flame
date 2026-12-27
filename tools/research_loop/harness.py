"""Talking to a coding-agent harness, without caring which one it is.

The contract, chosen so one config line works for every harness:

    <agent_cmd...> "<prompt>"     prompt as the LAST argv element, stdin closed
    stdout                        the answer, JSON somewhere inside it

That form is what `claude -p`, `pi --print`, `opencode run` and
`grok --prompt` all accept. Two consequences worth knowing:

  * A single argv element is capped by the kernel at 128 KiB
    (MAX_ARG_STRLEN = 32 pages), so a prompt above PROMPT_LIMIT_BYTES is
    refused here rather than failing obscurely inside the harness.
  * Agents wrap JSON in prose or fences often enough that the parser has to
    hunt for it. `extract_json` tries the whole string, then fences, then a
    balanced scan.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

PROMPT_LIMIT_BYTES = 120_000
RAW_KEEP_CHARS = 20_000


class HarnessError(RuntimeError):
    """The harness could not answer. A failed candidate, not a crash."""


def load_config(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError as exc:  # python < 3.11
        raise HarnessError("tomllib is missing; python 3.11+ is required") from exc
    if not path.exists():
        raise HarnessError(f"no config at {path}")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def render(template_path: Path, mapping: dict[str, str]) -> str:
    """Fill a {{KEY}} template. Braces in the payload stay literal."""
    if not template_path.exists():
        raise HarnessError(f"no prompt template at {template_path}")
    text = template_path.read_text()
    for key, value in mapping.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def call_agent(cmd: list[str], prompt: str, timeout_s: int, cwd: Path | None = None) -> str:
    if not cmd:
        raise HarnessError("agent_cmd is empty")
    size = len(prompt.encode())
    if size > PROMPT_LIMIT_BYTES:
        raise HarnessError(
            f"prompt is {size} bytes; a single argv element caps at 128 KiB. "
            "Trim the seed set or the facts file."
        )
    argv = [*cmd, prompt]
    try:
        proc = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=timeout_s, cwd=str(cwd) if cwd else None,
        )
    except FileNotFoundError as exc:
        raise HarnessError(f"agent command not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise HarnessError(f"agent timed out after {timeout_s}s: {' '.join(cmd)}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:400]
        raise HarnessError(f"agent exited {proc.returncode}: {detail}")
    return proc.stdout or ""


def extract_json(text: str):
    """The first JSON value in the harness output, fences and prose tolerated."""
    text = (text or "").strip()
    if not text:
        raise HarnessError("the harness printed nothing")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for fence in ("```json", "```JSON", "```"):
        if fence in text:
            start = text.index(fence) + len(fence)
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    raise HarnessError("no JSON value found in the harness output")


def budget_block(cfg: dict) -> str:
    budget = cfg.get("budget") or {}
    per_run = float(budget.get("minutes_per_run_tier0", 3.0))
    available = float(budget.get("gpu_minutes_available", 0))
    tier0_runs = 4
    tier1_runs = 17 * 3
    return (
        f"- One GPU, {available:.0f} minutes available in this round.\n"
        f"- Calibration: one training run is about {per_run:.1f} minutes.\n"
        f"- tier 0 = 4 tasks x 1 seed = {tier0_runs} runs "
        f"(~{tier0_runs * per_run:.0f} min); tier 1 = 17 tasks x 3 seeds = "
        f"{tier1_runs} runs (~{tier1_runs * per_run:.0f} min).\n"
        f"- A claim that needs the paired 10-seed protocol costs 10x a tier-0 arm."
    )
