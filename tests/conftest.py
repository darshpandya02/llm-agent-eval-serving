"""Offline fixtures: a tiny corpus, deterministic fake encoders and a fake chat model."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agenteval.llm import ModelSpec
from agenteval.retrieval import DenseIndex, Retriever, tokenize

DOCS = [
    ("files_deleted.html", "Deleted files", "Restore deleted files from the trash bin. Open Deleted files and click Restore."),
    ("user_2fa.html", "Two-factor", "Enable two-factor authentication with a TOTP app. Generate backup codes in case the phone is lost."),
    ("calendar.html", "Calendar", "Create a calendar event and invite attendees. Subscribe to a calendar via URL."),
    ("files_sharing.html", "Sharing", "Share a file with a public link. Set a password and an expiry date on the link."),
    ("contacts.html", "Contacts", "Import contacts from a vCard file. Export the address book."),
]


def make_chunks():
    return [
        {"id": i, "page": p, "anchor": "a", "section": f"{p}#a", "url": f"https://example.test/{p}#a",
         "title": h, "path": [h], "part": 0, "text": t}
        for i, (p, h, t) in enumerate(DOCS)
    ]


class HashEmbedder:
    """Bag of hashed tokens, L2-normalised. Similar wording -> similar vectors."""

    dim = 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for r, t in enumerate(texts):
            for tok in tokenize(t):
                out[r, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


class OverlapReranker:
    """Scores a passage by how many query tokens it contains (times 3, like a logit)."""

    def score(self, query, passages):
        q = set(tokenize(query))
        return np.array([3.0 * len(q & set(tokenize(p))) for p in passages], dtype="float32")


@pytest.fixture
def chunks():
    return make_chunks()


@pytest.fixture
def retriever(chunks):
    from agenteval.chunking import model_text

    emb = HashEmbedder()
    dense = DenseIndex(emb.encode([model_text(c) for c in chunks]))
    return Retriever(chunks, dense, lambda q: emb.encode([q]), OverlapReranker())


class FakeChat(BaseChatModel):
    """Returns a canned reply with usage metadata, or raises if told to."""

    reply: str = "Open Deleted files and click Restore [1]."
    prompt_tokens: int = 120
    completion_tokens: int = 12
    fail: bool = False
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        object.__setattr__(self, "calls", self.calls + 1)
        if self.fail:
            raise ConnectionError("backend down")
        msg = AIMessage(content=self.reply, usage_metadata={
            "input_tokens": self.prompt_tokens, "output_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens})
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture
def fake_models():
    return {
        "large": (ModelSpec("big-model", "http://big/v1", "large"), FakeChat(reply="large answer")),
        "small": (ModelSpec("small-model", "http://small/v1", "small"), FakeChat(reply="small answer")),
    }
