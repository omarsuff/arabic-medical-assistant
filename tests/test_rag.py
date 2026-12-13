def test_retrieves_relevant_entry(kb):
    titles = [e["title_en"] for e, _ in kb.search("I have a headache and fever", k=3)]
    assert "Headache with fever" in titles


def test_retrieves_from_arabic_keywords(kb):
    top = kb.search("حرقان في البول", k=1)[0][0]
    assert top["title_en"] == "Urinary tract infection"


def test_context_contains_specialty(kb):
    ctx = kb.format_context(kb.search("chest pain", k=1))
    assert "Recommended specialty at our hospital" in ctx
