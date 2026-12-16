"""Prompt-versioned LLM judge: is a generated answer correct given the reference?

Prompts live in judge/prompts/<version>.txt and are filled with
{question}, {reference} and {answer}. The judge must end with a line
"VERDICT: correct" or "VERDICT: incorrect"; parse_verdict also accepts a few
looser shapes because small models drift from the format.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import config

_VERDICT_LINE = re.compile(r"verdict\s*[:=\-]?\s*\**\s*(correct|incorrect|wrong|right|yes|no|pass|fail)\b", re.I)
_JSON = re.compile(r"\{[^{}]*\}", re.S)
_WORD = re.compile(r"\b(incorrect|correct)\b", re.I)
_MAP = {"correct": True, "right": True, "yes": True, "pass": True,
        "incorrect": False, "wrong": False, "no": False, "fail": False}


def available_versions(folder: Path = config.JUDGE_PROMPTS) -> list[str]:
    return sorted(p.stem for p in folder.glob("v*.txt"))


def load_prompt(version: str, folder: Path = config.JUDGE_PROMPTS) -> str:
    return (folder / f"{version}.txt").read_text()


def render(template: str, question: str, reference: str, answer: str) -> str:
    # str.replace rather than str.format so braces inside answers cannot break it
    return (template.replace("{question}", question)
                    .replace("{reference}", reference)
                    .replace("{answer}", answer))


def parse_verdict(text: str) -> bool | None:
    """True = correct, False = incorrect, None = could not parse."""
    if not text:
        return None
    m = list(_VERDICT_LINE.finditer(text))
    if m:
        return _MAP[m[-1].group(1).lower()]
    for blob in _JSON.findall(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        v = str(obj.get("verdict", obj.get("label", ""))).strip().lower()
        if v in _MAP:
            return _MAP[v]
        if isinstance(obj.get("correct"), bool):
            return obj["correct"]
    words = {w.lower() for w in _WORD.findall(text)}
    if len(words) == 1:
        return words.pop() == "correct"
    return None


@dataclass
class Judgement:
    verdict: bool | None
    raw: str


class Judge:
    def __init__(self, chat_model, version: str, folder: Path = config.JUDGE_PROMPTS):
        self.model = chat_model
        self.version = version
        self.template = load_prompt(version, folder)

    def __call__(self, question: str, reference: str, answer: str) -> Judgement:
        msg = self.model.invoke(render(self.template, question, reference, answer))
        text = getattr(msg, "content", str(msg))
        return Judgement(parse_verdict(text), text)
