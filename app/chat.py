"""The conversation engine.

One turn:
  1. Load the session history (multi-turn context).
  2. Retrieve knowledge-base entries for the latest user message (RAG).
  3. Call the LLM with: system prompt + history + retrieved context + user message,
     the tool definitions, and a JSON schema for text answers.
  4a. Model answered in text  -> {"type": "answer", ...}
  4b. Model called a tool     -> run it against hospital data.
        resolved   -> return the tool's structured action JSON as-is.
        unresolved -> give the tool result back to the model, which asks a
                      clarifying question (text answer).

The backend, not the model, decides the response shape, so a response is
always either an answer or an action, never a mix.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from typing import Any

from .hospital import HospitalData
from .prompts import ANSWER_SCHEMA, build_context_message, build_system_prompt
from .rag import KnowledgeBase
from .text_utils import is_arabic
from .tools import ACTION_LIST_BRANCHES, ACTION_LIST_DOCTORS, ACTION_LIST_SPECIALIZATIONS, TOOL_SCHEMAS, HospitalTools

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3

# Lookup questions about hospital data (branches, doctors, specializations). If the model
# answers one of these in plain text, it is asked again with a tool call required, because
# action requests must return structured data.
_LOOKUP_PATTERN = re.compile(
    # Plural/list words only, so "should I see a doctor?" stays a medical question.
    r"\b(branch(es)?|locations|doctors|physicians|specialties|specialities|speciali[sz]ations|departments|clinics|"
    r"cardiologists|neurologists|dermatologists|pediatricians|gynecologists|orthopedists)\b"
    r"|فروع|فرع|الفروع|دكاتره|دكاترة|الدكاتره|اطباء|أطباء|الاطباء|الأطباء|تخصصات|التخصصات|اقسام|أقسام|عيادات",
    re.IGNORECASE)
SOURCE_MIN_SCORE = 0.30


def _compact(payload: dict) -> dict:
    """A shorter version of an action result for conversation history."""
    out = {k: v for k, v in payload.items()
           if k not in ("specializations_detail", "branch_address", "doctor_name_ar")}
    if "doctors" in out:
        out["doctors"] = [{k: d.get(k) for k in ("id", "name", "specialty", "branch")} for d in out["doctors"]]
    if "branches" in out:
        out["branches"] = [{k: b.get(k) for k in ("id", "city", "specializations")} for b in out["branches"]]
    return out


class SessionStore:
    """In-memory conversation history per session (swap for Redis in production)."""

    def __init__(self, max_messages: int = 30):
        self.max_messages = max_messages
        self._data: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._data.get(session_id, []))

    def append(self, session_id: str, messages: list[dict]) -> None:
        with self._lock:
            history = self._data.setdefault(session_id, []) + messages
            # Trim from the front, but only at a user message so a tool call is never
            # separated from its tool result.
            while len(history) > self.max_messages:
                nxt = next((i for i, m in enumerate(history[1:], 1) if m["role"] == "user"), None)
                if nxt is None:
                    break
                history = history[nxt:]
            self._data[session_id] = history

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)


class ChatEngine:
    def __init__(self, client, model: str, hospital: HospitalData, kb: KnowledgeBase,
                 top_k: int = 3, max_history: int = 30, structured_output: bool = True):
        self.client = client
        self.model = model
        self.h = hospital
        self.kb = kb
        self.tools = HospitalTools(hospital)
        self.top_k = top_k
        self.sessions = SessionStore(max_history)
        self.system_prompt = build_system_prompt(hospital)
        # Optional request features. Providers differ (e.g. not every model accepts a JSON
        # schema together with tools); anything a provider rejects is dropped and remembered.
        self.optional_params: dict[str, Any] = {"parallel_tool_calls": False}
        if structured_output:
            self.optional_params["response_format"] = ANSWER_SCHEMA

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex

    def _retrieval_query(self, history: list[dict], message: str) -> str:
        # Include the previous user message so short follow-ups ("and if it gets worse?")
        # still retrieve the right condition.
        prev = [m["content"] for m in history if m["role"] == "user" and isinstance(m.get("content"), str)]
        return "\n".join(prev[-1:] + [message])

    def _call_llm(self, messages: list[dict], tool_choice: str = "auto"):
        tool_errors = 0
        while True:
            try:
                return self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=TOOL_SCHEMAS, tool_choice=tool_choice,
                    **self.optional_params,
                )
            except Exception as e:  # noqa: BLE001
                if getattr(e, "status_code", None) != 400:
                    raise
                text = str(e).lower()
                # The model produced an invalid tool call (e.g. it "called" its JSON answer format as
                # a tool). Retry once; if it happens again, forbid tools so it must answer in text.
                if "tool_use_failed" in text or "tool call" in text:
                    tool_errors += 1
                    if tool_errors > 2:
                        raise
                    log.warning("Invalid tool call from the model (attempt %d); retrying", tool_errors)
                    if tool_errors == 2:
                        tool_choice = "none"
                    continue
                unsupported = [k for k in self.optional_params
                               if k in text or (k == "response_format" and ("json" in text or "schema" in text))]
                if not unsupported:
                    raise
                for k in unsupported:
                    log.warning("Provider rejected %r; continuing without it", k)
                    self.optional_params.pop(k)

    def handle(self, session_id: str, message: str) -> dict[str, Any]:
        history = self.sessions.get(session_id)
        user_msg = {"role": "user", "content": message}

        results = self.kb.search(self._retrieval_query(history, message), self.top_k)
        language = "Arabic" if is_arabic(message) else "English"
        context_msg = {"role": "system", "content": build_context_message(
            self.h, self.kb.format_context(results), language)}

        messages = [{"role": "system", "content": self.system_prompt}, *history, context_msg, user_msg]
        turn: list[dict] = [user_msg]  # what gets saved to history (without the RAG context)

        is_lookup = bool(_LOOKUP_PATTERN.search(message))
        for _ in range(MAX_TOOL_ROUNDS):
            msg = self._call_llm(messages).choices[0].message
            if not msg.tool_calls and is_lookup and len(turn) == 1:
                log.info("Lookup question answered without a tool; asking again with a tool required")
                retry = self._call_llm(messages, tool_choice="required").choices[0].message
                if retry.tool_calls:
                    msg = retry
            # Some models occasionally return an empty message: ask again (up to twice).
            for _attempt in range(2):
                if msg.tool_calls or self._parse_answer(msg.content)[0]:
                    break
                log.warning("Empty reply from the model; retrying")
                msg = self._call_llm(messages).choices[0].message

            if msg.tool_calls:
                call = msg.tool_calls[0]
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                args = self._fill_missing_args(call.function.name, args, message)
                outcome = self.tools.execute(call.function.name, args)
                log.info("tool %s(%s) -> %s", call.function.name, args, "resolved" if outcome.resolved else outcome.feedback.get("status"))
                assistant_call = {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": call.id, "type": "function",
                                    "function": {"name": call.function.name, "arguments": call.function.arguments or "{}"}}],
                }
                tool_result = {"role": "tool", "tool_call_id": call.id,
                               "content": json.dumps(outcome.final or outcome.feedback, ensure_ascii=False)}
                messages += [assistant_call, tool_result]
                # History keeps a compact copy, so long sessions stay small and focused.
                saved_result = {**tool_result, "content": json.dumps(_compact(outcome.final), ensure_ascii=False)} \
                    if outcome.resolved else tool_result
                turn += [assistant_call, saved_result]
                if outcome.resolved:
                    self.sessions.append(session_id, turn)
                    return outcome.final
                continue  # let the model ask a clarifying question

            answer, suggested = self._parse_answer(msg.content)
            if not answer:
                answer = self._fallback_text(message)
            used_tools = len(turn) > 1  # a clarifying question after a tool call, not a medical answer
            turn.append({"role": "assistant", "content": answer})
            self.sessions.append(session_id, turn)
            return self._answer_payload(answer, suggested, [] if used_tools else results)

        # The model kept calling tools without resolving anything.
        fallback = self._fallback_text(message)
        turn.append({"role": "assistant", "content": fallback})
        self.sessions.append(session_id, turn)
        return self._answer_payload(fallback, None, [])

    @staticmethod
    def _fallback_text(message: str) -> str:
        return ("عذراً، لم أتمكن من إكمال طلبك. هل يمكنك توضيحه أكثر؟" if is_arabic(message)
                else "Sorry, I couldn't complete that request. Could you rephrase it?")

    @staticmethod
    def _parse_answer(content: str | None) -> tuple[str, str | None]:
        """Read the {"answer", "suggested_specialty"} JSON; tolerate code fences or plain text."""
        if not content:
            return "", None
        text = content.strip()
        candidates = [text]
        fenced = re.search(r"\{.*\}", text, re.DOTALL)
        if fenced:
            candidates.append(fenced.group(0))
        for c in candidates:
            try:
                data = json.loads(c)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and "answer" in data:
                return str(data["answer"]).strip(), data.get("suggested_specialty")
        return text, None  # model ignored the format: treat it as plain text

    def _fill_missing_args(self, tool: str, args: dict, message: str) -> dict:
        """Add a branch/specialization the user clearly named but the model left out of a lookup.

        Example: "Which branches have psychiatry?" called as list_branches() with no filter.
        Only fills empty arguments, and only when exactly one branch/specialty is named.
        """
        filled = dict(args)
        if tool in (ACTION_LIST_BRANCHES, ACTION_LIST_DOCTORS) and not filled.get("specialization"):
            spec = self.h.specialization_mentioned(message)
            if spec:
                filled["specialization"] = spec["name_en"]
        if tool in (ACTION_LIST_DOCTORS, ACTION_LIST_SPECIALIZATIONS) and not filled.get("branch"):
            branch = self.h.branch_mentioned(message)
            if branch:
                filled["branch"] = branch["city_en"]
        if filled != args:
            log.info("Filled missing %s arguments from the user's message: %s", tool, filled)
        return filled

    def _answer_payload(self, answer: str, suggested: str | None, results) -> dict[str, Any]:
        spec = self.h.find_specialization(suggested) if suggested else None
        # Sources belong to medical answers, which always suggest a specialty. A reply about
        # bookings or doctors (no suggested specialty) shows none.
        if not spec:
            results = []
        return {
            "type": "answer",
            "answer": answer,
            "suggested_specialty": spec["name_en"] if spec else None,
            "suggested_specialty_id": spec["id"] if spec else None,
            "sources": [{"id": e["id"], "title": e["title_en"]} for e, score in results if score >= SOURCE_MIN_SCORE],
        }
