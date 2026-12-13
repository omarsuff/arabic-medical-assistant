"""Test fixtures: real hospital data + KB, with a fake embedder and a scripted fake LLM.

No network or API key is needed to run the tests.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chat import ChatEngine  # noqa: E402
from app.hospital import HospitalData  # noqa: E402
from app.rag import KnowledgeBase  # noqa: E402
from app.text_utils import tokens  # noqa: E402

DIM = 256


def fake_embed(texts: list[str]) -> np.ndarray:
    """Bag-of-words hashing embedder: deterministic, offline, shared-word similarity."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in tokens(t):
            out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    return out


def text_reply(answer: str, specialty: str | None = None):
    content = json.dumps({"answer": answer, "suggested_specialty": specialty}, ensure_ascii=False)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))])


def tool_reply(name: str, args: dict, content: str | None = None, call_id: str = "call_1"):
    call = SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[call]))])


class FakeLLM:
    """Mimics client.chat.completions.create, returning queued replies and recording requests."""

    def __init__(self):
        self.replies: list = []
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def queue(self, *replies):
        self.replies.extend(replies)

    def _create(self, **kwargs):
        # Copy the message list: the engine keeps appending to it after the call.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies.pop(0)


@pytest.fixture(scope="session")
def hospital() -> HospitalData:
    return HospitalData.load(ROOT / "data" / "hospital.json")


@pytest.fixture(scope="session")
def kb(hospital) -> KnowledgeBase:
    k = KnowledgeBase.load(ROOT / "data" / "medical_kb.json", hospital.spec_by_id, fake_embed)
    k.build()
    return k


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def engine(llm, hospital, kb) -> ChatEngine:
    return ChatEngine(llm, "fake-model", hospital, kb, top_k=3, max_history=30)
