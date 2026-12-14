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
from types import SimpleNamespace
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
# Sources shown to the user must score close to the best match; weaker hits (e.g. "Ear pain"
# for chest pain, matched only on the word "pain") still feed the model but are not listed.
SOURCE_MARGIN = 0.15
# A message whose best knowledge-base match scores below this is treated as a follow-up and is
# searched together with the previous user message.
FOLLOW_UP_MAX_SCORE = 0.5

_BRANCH_WORDS = re.compile(r"\b(branch(es)?|locations)\b|فروع|فرع|الفروع", re.IGNORECASE)
_SPEC_WORDS = re.compile(r"\b(specialties|specialities|speciali[sz]ations|departments|clinics)\b"
                         r"|تخصصات|التخصصات|اقسام|أقسام|عيادات", re.IGNORECASE)


# "a branch in Riyadh?" / "فرع في الرياض؟": the place the user asks about, even if we have no branch there.
_LOCATION_PATTERN = re.compile(r"\b(?:in|at|near)\s+([A-Za-z][A-Za-z\-]+)|(?:^|\s)(?:في|ب)\s+([\u0621-\u064a]+)",
                               re.IGNORECASE)
_NOT_LOCATIONS = {"egypt", "مصر", "the", "your", "you", "all", "each", "every", "which", "my", "them", "it",
                  "total", "general", "person", "town", "city"}


def _asked_location(message: str) -> str | None:
    if not _BRANCH_WORDS.search(message):
        return None
    m = _LOCATION_PATTERN.search(message)
    if not m:
        return None
    place = m.group(1) or m.group(2)
    return None if place.lower() in _NOT_LOCATIONS else place


def _guess_lookup_call(message: str):
    """Pick the lookup tool from the question's wording, for when the model won't call one."""
    if _BRANCH_WORDS.search(message):
        name = ACTION_LIST_BRANCHES
    elif _SPEC_WORDS.search(message):
        name = ACTION_LIST_SPECIALIZATIONS
    elif _LOOKUP_PATTERN.search(message):
        name = ACTION_LIST_DOCTORS
    else:
        return None
    call = SimpleNamespace(id="call_fallback", function=SimpleNamespace(name=name, arguments="{}"))
    return SimpleNamespace(content=None, tool_calls=[call])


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

    def _retrieve(self, history: list[dict], message: str):
        """Search the knowledge base for this message. A message that names its own symptoms is
        searched alone, so the previous topic cannot pull results away from it. A short follow-up
        ("and if it gets worse?") matches nothing well on its own, so it is searched together with
        the previous user message."""
        results = self.kb.search(message, self.top_k)
        if results and results[0][1] >= FOLLOW_UP_MAX_SCORE:
            return results
        prev = [m["content"] for m in history if m["role"] == "user" and isinstance(m.get("content"), str)]
        if not prev:
            return results
        return self.kb.search(prev[-1] + "\n" + message, self.top_k)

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

    def _next_message(self, messages: list[dict], message: str, is_lookup: bool):
        """One model reply. If the provider still rejects the model's output after the retries in
        _call_llm (e.g. "Tool choice is none, but model called a tool"), a lookup question falls back
        to choosing the lookup from its wording, and anything else to an empty reply, which ends in
        the "please rephrase" text instead of an error."""
        try:
            return self._call_llm(messages).choices[0].message
        except Exception as e:  # noqa: BLE001
            if getattr(e, "status_code", None) != 400 or "tool" not in str(e).lower():
                raise
            log.warning("Model reply rejected by the provider: %s", e)
            guessed = _guess_lookup_call(message) if is_lookup else None
            return guessed or SimpleNamespace(content="", tool_calls=None)

    def handle(self, session_id: str, message: str) -> dict[str, Any]:
        history = self.sessions.get(session_id)
        user_msg = {"role": "user", "content": message}

        results = self._retrieve(history, message)
        language = "Arabic" if is_arabic(message) else "English"
        context_msg = {"role": "system", "content": build_context_message(
            self.h, self.kb.format_context(results), language)}

        messages = [{"role": "system", "content": self.system_prompt}, *history, context_msg, user_msg]
        turn: list[dict] = [user_msg]  # what gets saved to history (without the RAG context)

        is_lookup = bool(_LOOKUP_PATTERN.search(message))
        for _ in range(MAX_TOOL_ROUNDS):
            msg = self._next_message(messages, message, is_lookup and len(turn) == 1)
            if not msg.tool_calls and is_lookup and len(turn) == 1:
                log.info("Lookup question answered without a tool; asking again with a tool required")
                try:
                    retry = self._call_llm(messages, tool_choice="required").choices[0].message
                except Exception as e:  # noqa: BLE001
                    # Some providers reject the request when the model still won't call a tool.
                    if getattr(e, "status_code", None) != 400:
                        raise
                    log.warning("Model refused the required tool call; choosing the lookup from the question")
                    retry = None
                if retry is not None and retry.tool_calls:
                    msg = retry
                else:
                    guessed = _guess_lookup_call(message)
                    if guessed:
                        msg = guessed
            # Some models occasionally return an empty message: ask again (up to twice).
            for _attempt in range(2):
                if msg.tool_calls or self._parse_answer(msg.content)[0]:
                    break
                log.warning("Empty reply from the model; retrying")
                msg = self._next_message(messages, message, False)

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
            if not used_tools:
                answer = self._ensure_booking_offer(answer, suggested, message)
            turn.append({"role": "assistant", "content": answer})
            self.sessions.append(session_id, turn)
            return self._answer_payload(answer, suggested, [] if used_tools else results, message)

        # The model kept calling tools without resolving anything.
        fallback = self._fallback_text(message)
        turn.append({"role": "assistant", "content": fallback})
        self.sessions.append(session_id, turn)
        return self._answer_payload(fallback, None, [])

    def _ensure_booking_offer(self, answer: str, suggested: str | None, message: str) -> str:
        """Every medical answer must end by offering a booking. The prompt asks for it; if the
        model still ends a medical answer without a question, add the offer here."""
        spec = self.h.find_specialization(suggested) if suggested else None
        if not spec or answer.rstrip().endswith(("?", "؟")):
            return answer
        if is_arabic(message):
            offer = f"هل تود أن أحجز لك موعداً مع طبيب {spec['name_ar']} لدينا؟"
        else:
            offer = f"Would you like me to book you an appointment with one of our {spec['name_en']} doctors?"
        return f"{answer.rstrip()} {offer}"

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
        if tool == ACTION_LIST_BRANCHES and not filled.get("city"):
            branch = self.h.branch_mentioned(message)
            city = branch["city_en"] if branch else _asked_location(message)
            if city:
                filled["city"] = city
        if filled != args:
            log.info("Filled missing %s arguments from the user's message: %s", tool, filled)
        return filled

    def _answer_payload(self, answer: str, suggested: str | None, results, message: str = "") -> dict[str, Any]:
        spec = self.h.find_specialization(suggested) if suggested else None
        # Sources belong to medical answers, which always suggest a specialty. A reply about
        # bookings or doctors (no suggested specialty) shows none.
        if not spec:
            results = []
        best = max((score for _, score in results), default=0.0)
        results = [(e, score) for e, score in results
                   if score >= SOURCE_MIN_SCORE and score >= best - SOURCE_MARGIN]
        # Prefer sources that share a symptom word with the message; an entry that only scored on
        # embedding similarity (e.g. "Ear pain" for chest pain) is not listed. If none share a word
        # (dialect phrasing), keep the embedding matches.
        overlapping = [(e, score) for e, score in results if self.kb.shares_keywords(message, e)]
        if overlapping:
            results = overlapping
        return {
            "type": "answer",
            "answer": answer,
            "suggested_specialty": spec["name_en"] if spec else None,
            "suggested_specialty_id": spec["id"] if spec else None,
            "sources": [{"id": e["id"], "title": e["title_en"]} for e, score in results],
        }
