"""Eval gate: compare measured metrics with the floors in config/thresholds.json.

Each threshold names a results file, a dotted path into it and a minimum.
A missing results file is a failure unless the check is skipped explicitly
(CI skips the checks that need a live LLM).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    name: str
    status: str  # "pass", "fail", "skip"
    value: float | None
    minimum: float
    detail: str = ""


def dig(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            raise KeyError(path)
    return obj


def run_checks(thresholds: dict, results_dir: Path, skip_groups: set[str] = frozenset()) -> list[CheckResult]:
    out: list[CheckResult] = []
    for name, spec in thresholds["checks"].items():
        minimum = float(spec["min"])
        if spec.get("group") in skip_groups:
            out.append(CheckResult(name, "skip", None, minimum, f"group {spec['group']} skipped"))
            continue
        path = results_dir / spec["file"]
        if not path.exists():
            out.append(CheckResult(name, "fail", None, minimum, f"{spec['file']} missing"))
            continue
        try:
            value = float(dig(json.loads(path.read_text()), spec["path"]))
        except (KeyError, TypeError, ValueError):
            out.append(CheckResult(name, "fail", None, minimum, f"{spec['path']} not found in {spec['file']}"))
            continue
        status = "pass" if value >= minimum else "fail"
        out.append(CheckResult(name, status, value, minimum))
    return out


def passed(results: list[CheckResult]) -> bool:
    return all(r.status != "fail" for r in results)
