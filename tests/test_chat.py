import json
from types import SimpleNamespace

from tests.conftest import text_reply, tool_reply


def test_medical_question_returns_answer(engine, llm):
    llm.queue(text_reply("Rest and drink fluids... Would you like to book with Internal Medicine?", "Internal Medicine"))
    out = engine.handle("s1", "I've had a severe headache and fever for two days")
    assert out["type"] == "answer"
    assert "action" not in out
    assert out["suggested_specialty"] == "Internal Medicine" and out["suggested_specialty_id"] == "SPC-01"
    assert any(s["title"] == "Headache with fever" for s in out["sources"])
    # RAG context was injected into the request
    sent = llm.requests[0]["messages"]
    assert any(m["role"] == "system" and "Headache with fever" in m["content"] for m in sent)
    assert llm.requests[0]["tools"] and llm.requests[0]["response_format"]["type"] == "json_schema"


def test_action_returns_pure_structured_data(engine, llm):
    # Even if the model also writes some text, the response is only the action.
    llm.queue(tool_reply("book_appointment", {"doctor_name": "Dr. Sarah", "specialization": "Neurology", "branch": "Cairo"},
                         content="Sure, booking now!"))
    out = engine.handle("s2", "Yes, I want to book with Dr. Sarah in Neurology at the Cairo branch")
    assert out["type"] == "action" and out["action"] == "book_appointment"
    assert "answer" not in out
    assert out["doctor_name"] == "Dr. Sarah Hassan" and out["hospital_id"] == "HG-01"
    assert len(llm.requests) == 1


def test_unresolved_tool_leads_to_clarifying_question(engine, llm):
    llm.queue(
        tool_reply("book_appointment", {"doctor_name": "Sarah"}),
        text_reply("We have two doctors named Sarah: Dr. Sarah Hassan (Neurology) and Dr. Sarah Adel (Dermatology). Which one?"),
    )
    out = engine.handle("s3", "Book me with Dr. Sarah")
    assert out["type"] == "answer" and "Which one" in out["answer"]
    assert out["sources"] == []
    # The second LLM call saw the tool's feedback
    tool_msgs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["status"] == "multiple_doctors_match"


def test_multi_turn_context_is_kept(engine, llm):
    llm.queue(text_reply("This sounds like a migraine... book with Neurology?", "Neurology"))
    engine.handle("s4", "I get throbbing headaches on one side with nausea")
    # Branch given but no doctor: the bot must ask which doctor (here: confirm the only one), not book.
    llm.queue(tool_reply("book_appointment", {"specialization": "Neurology", "branch": "Alexandria"}),
              text_reply("Our neurologist in Alexandria is Dr. Islam Ashour. Shall I book with him?"))
    out = engine.handle("s4", "Yes please, in Alexandria")
    assert out["type"] == "answer" and "Islam Ashour" in out["answer"]
    tool_feedback = json.loads(next(m["content"] for m in llm.requests[2]["messages"] if m["role"] == "tool"))
    assert tool_feedback["status"] == "choose_doctor"
    second = llm.requests[1]["messages"]
    assert any(m["role"] == "user" and "throbbing" in (m["content"] or "") for m in second)
    assert any(m["role"] == "assistant" and "migraine" in (m["content"] or "") for m in second)
    # The user confirms the doctor: now it books.
    llm.queue(tool_reply("book_appointment", {"doctor_name": "Islam Ashour", "specialization": "Neurology", "branch": "Alexandria"}))
    out = engine.handle("s4", "Yes, book with him")
    assert out["action"] == "book_appointment" and out["doctor_name"] == "Dr. Islam Ashour"
    roles = [m["role"] for m in engine.sessions.get("s4")]
    assert roles == ["user", "assistant", "user", "assistant", "tool", "assistant", "user", "assistant", "tool"]


def test_sessions_are_isolated(engine, llm):
    llm.queue(text_reply("a"), text_reply("b"))
    engine.handle("A", "hello from A")
    engine.handle("B", "hello from B")
    assert all("from A" not in (m.get("content") or "") for m in engine.sessions.get("B"))


def test_history_trimming_keeps_tool_pairs(engine):
    store = engine.sessions
    store.max_messages = 4
    turn = [{"role": "user", "content": "u"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
            {"role": "tool", "tool_call_id": "x", "content": "{}"}]
    for _ in range(3):
        store.append("t", turn)
    h = store.get("t")
    assert h[0]["role"] == "user" and len(h) <= 4


def test_plain_text_fallback_when_schema_ignored(engine, llm):
    llm.queue(SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="plain text reply", tool_calls=None))]))
    out = engine.handle("s5", "hi")
    assert out["type"] == "answer" and out["answer"] == "plain text reply"


class _BadRequest(Exception):
    status_code = 400


def test_provider_rejecting_json_schema_falls_back(engine, llm):
    calls = []
    original = llm._create

    def create(**kwargs):
        calls.append(set(kwargs))
        if "response_format" in kwargs:
            raise _BadRequest("response_format json_schema is not supported with tools for this model")
        return original(**kwargs)

    llm.chat.completions.create = create
    llm.queue(text_reply("Rest and hydrate.", "Internal Medicine"))
    out = engine.handle("s6", "I have a fever")
    assert out["answer"].startswith("Rest and hydrate.")
    assert "response_format" in calls[0] and "response_format" not in calls[1]
    assert "response_format" not in engine.optional_params  # remembered for later turns


def test_answer_parsed_from_code_fence(engine, llm):
    fenced = '```json\n{"answer": "Hello", "suggested_specialty": null}\n```'
    llm.queue(SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=fenced, tool_calls=None))]))
    assert engine.handle("s7", "hi")["answer"] == "Hello"


def test_invalid_tool_call_retries_then_forbids_tools(engine, llm):
    seen = []
    original = llm._create

    def create(**kwargs):
        seen.append(kwargs["tool_choice"])
        if len(seen) <= 2:
            raise _BadRequest("Tool call validation failed: attempted to call tool 'JSON' which was not in request.tools")
        return original(**kwargs)

    llm.chat.completions.create = create
    llm.queue(text_reply("Which doctor would you like?"))
    out = engine.handle("s8", "book with Sarah")
    assert out["answer"] == "Which doctor would you like?"
    assert seen == ["auto", "auto", "none"]  # retry once, then text only
    assert "response_format" in engine.optional_params  # a tool error must not disable JSON schema


def test_reply_language_is_stated_per_message(engine, llm):
    llm.queue(text_reply("en"), text_reply("ar"))
    engine.handle("s9", "I have a headache")
    engine.handle("s10", "عندي صداع")
    ctx = [next(m["content"] for m in r["messages"] if m["role"] == "system" and "latest message is in" in m["content"])
           for r in llm.requests]
    assert "in English" in ctx[0] and "in Arabic" in ctx[1]


def test_history_stores_compact_action_results(engine, llm):
    llm.queue(tool_reply("list_specializations", {"branch": "Alexandria"}))
    out = engine.handle("s11", "What specializations are in Alexandria?")
    assert "specializations_detail" in out  # the user still gets the full result
    saved = json.loads(engine.sessions.get("s11")[-1]["content"])
    assert "specializations_detail" not in saved and saved["specializations"]


def test_lookup_answered_in_text_is_retried_with_tool_required(engine, llm):
    choices = []
    original = llm._create

    def create(**kwargs):
        choices.append(kwargs["tool_choice"])
        return original(**kwargs)

    llm.chat.completions.create = create
    llm.queue(text_reply("We have branches in Cairo, Giza..."), tool_reply("list_branches", {}))
    out = engine.handle("s12", "ما هي فروع المستشفى؟")
    assert out["type"] == "action" and out["action"] == "list_branches"
    assert choices == ["auto", "required"]


def test_medical_question_is_not_forced_to_a_tool(engine, llm):
    llm.queue(text_reply("Rest and fluids. Book with Internal Medicine?", "Internal Medicine"))
    out = engine.handle("s13", "I have a fever and headache")
    assert out["type"] == "answer" and len(llm.requests) == 1


def test_lookup_pattern_scope():
    from app.chat import _LOOKUP_PATTERN as P
    for q in ["Who are the cardiologists at the Mansoura branch?", "What specializations are in Alexandria?",
              "ما هي فروع المستشفى؟", "مين الدكاترة في فرع القاهرة", "Which branches offer pediatrics?"]:
        assert P.search(q), q
    for q in ["Should I see a doctor for this headache?", "I have chest pain", "عندي صداع ومحتاج دكتور؟"]:
        assert not P.search(q), q


def test_empty_reply_is_retried(engine, llm):
    empty = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=None))])
    llm.queue(empty, text_reply("Rest and fluids. Shall I book you with Internal Medicine?", "Internal Medicine"))
    out = engine.handle("s14", "I have a fever")
    assert out["answer"].startswith("Rest") and len(llm.requests) == 2


def test_missing_specialization_is_filled_from_message(engine, llm):
    llm.queue(tool_reply("list_branches", {}))  # the model forgot the filter
    out = engine.handle("s15", "Which branches have psychiatry?")
    assert out["specialty"] == "Psychiatry"
    assert {b["city"] for b in out["branches"]} == {"Cairo", "Mansoura"}


def test_missing_branch_is_filled_from_arabic_message(engine, llm):
    llm.queue(tool_reply("list_specializations", {}))
    out = engine.handle("s16", "ما هي التخصصات في فرع المنصورة؟")
    assert out["branch"] == "Mansoura"


def test_model_arguments_are_not_overridden(engine, llm):
    llm.queue(tool_reply("list_doctors", {"specialization": "Cardiology", "branch": "Cairo"}))
    out = engine.handle("s17", "cardiologists in Mansoura or Cairo?")
    assert out["branch"] == "Cairo"


def test_no_sources_on_non_medical_answers(engine, llm):
    llm.queue(text_reply("Dr. Sarah Hassan is a neurologist. Which doctor would you like?", None))
    out = engine.handle("s18", "Book with Dr. Sarah Hassan in dermatology")
    assert out["sources"] == []


def test_mentioned_helpers(hospital):
    assert hospital.specialization_mentioned("Which branches have psychiatry?")["name_en"] == "Psychiatry"
    assert hospital.specialization_mentioned("الفروع اللي فيها طب نفسي")["name_en"] == "Psychiatry"
    assert hospital.specialization_mentioned("what are your branches?") is None
    assert hospital.branch_mentioned("doctors in Alex")["city_en"] == "Alexandria"
    assert hospital.branch_mentioned("Cairo or Giza") is None  # two branches: don't guess


class _ToolRequiredRejected(Exception):
    status_code = 400

    def __str__(self):
        return "Error code: 400 - Tool choice is required, but model did not call a tool"


def test_rejected_required_tool_falls_back_to_lookup_from_question(engine, llm):
    original = llm._create

    def create(**kwargs):
        if kwargs["tool_choice"] == "required":
            raise _ToolRequiredRejected()
        return original(**kwargs)

    llm.chat.completions.create = create
    llm.queue(text_reply("We have branches everywhere..."))
    out = engine.handle("s20", "أي فروع فيها طب نفسي؟")
    assert out["type"] == "action" and out["action"] == "list_branches"
    cities = {b["city"] for b in out["branches"]}
    assert cities == {"Cairo", "Mansoura"}


def test_sources_only_close_to_best_match(engine, llm):
    from app.chat import SOURCE_MARGIN
    llm.queue(text_reply("Call 123 now. Would you like to book with Cardiology?", "Cardiology"))
    out = engine.handle("s21", "I have chest pain spreading to my left arm")
    assert out["sources"]
    scores = {e["id"]: s for e, s in engine.kb.search("I have chest pain spreading to my left arm", engine.top_k)}
    best = max(scores.values())
    assert all(scores[src["id"]] >= best - SOURCE_MARGIN for src in out["sources"])


def test_booking_offer_added_when_model_omits_it(engine, llm):
    llm.queue(text_reply("اتصل بالإسعاف على 123 فوراً.", "Cardiology"))
    out = engine.handle("s22", "عندي ألم في الصدر")
    assert out["answer"].startswith("اتصل بالإسعاف") and out["answer"].endswith("؟")
    assert "القلب" in out["answer"] or "Cardiology" not in out["answer"]


def test_booking_offer_not_duplicated(engine, llm):
    text = "Rest and fluids. Would you like to book with Internal Medicine?"
    llm.queue(text_reply(text, "Internal Medicine"))
    assert engine.handle("s23", "I have a fever")["answer"] == text


def test_retrieval_uses_previous_message_only_for_follow_ups(engine, kb, monkeypatch):
    from app.chat import FOLLOW_UP_MAX_SCORE
    queries = []
    entry = kb.entries[0]

    def search(query, k=3):
        queries.append(query)
        strong = "chest" in query and "\n" not in query
        return [(entry, FOLLOW_UP_MAX_SCORE + 0.2 if strong else 0.3)]

    monkeypatch.setattr(kb, "search", search)
    history = [{"role": "user", "content": "I have a sore throat and a fever"}]
    engine._retrieve(history, "I have chest pain and can't breathe")
    assert queries == ["I have chest pain and can't breathe"]  # new symptom: searched alone
    queries.clear()
    engine._retrieve(history, "and what if it gets worse?")
    assert queries == ["and what if it gets worse?", "I have a sore throat and a fever\nand what if it gets worse?"]


def test_branch_in_unknown_city_gets_a_text_answer(engine, llm):
    llm.queue(tool_reply("list_branches", {}),
              text_reply("We don't have a branch in Riyadh; all our branches are in Egypt: Cairo, Giza..."))
    out = engine.handle("s25", "Do you have a branch in Riyadh?")
    assert out["type"] == "answer" and "Riyadh" in out["answer"]
    tool_msg = next(m for m in llm.requests[1]["messages"] if m["role"] == "tool")
    assert "no_branch_in_city" in tool_msg["content"]


class _ToolNoneRejected(Exception):
    status_code = 400

    def __str__(self):
        return "Error code: 400 - Tool choice is none, but model called a tool"


def _always_rejected(**kwargs):
    raise _ToolNoneRejected()


def test_provider_rejection_on_lookup_falls_back_to_lookup(engine, llm):
    llm.chat.completions.create = _always_rejected
    out = engine.handle("s26", "What branches do you have?")
    assert out["type"] == "action" and len(out["branches"]) == 5


def test_provider_rejection_on_other_message_gives_rephrase_text(engine, llm):
    llm.chat.completions.create = _always_rejected
    out = engine.handle("s27", "I have a fever")
    assert out["type"] == "answer" and "rephrase" in out["answer"]


def test_sources_need_a_specific_shared_word(engine, kb):
    q = "I have chest pain and can't breathe"
    ear = next(e for e in kb.entries if e["id"] == "KB-007")
    chest = next(e for e in kb.entries if e["id"] == "KB-008")
    out = engine._answer_payload("x", "Cardiology", [(chest, 0.7), (ear, 0.65)], q)
    assert [s["id"] for s in out["sources"]] == ["KB-008"]
