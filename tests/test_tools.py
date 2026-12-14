import pytest

from app.tools import HospitalTools


@pytest.fixture
def tools(hospital):
    return HospitalTools(hospital)


def test_book_full_details_resolves_with_ids(tools):
    out = tools.execute("book_appointment", {"doctor_name": "Dr. Sarah", "specialization": "Neurology", "branch": "Cairo"})
    assert out.resolved
    f = out.final
    assert f["type"] == "action" and f["action"] == "book_appointment"
    assert f["doctor_name"] == "Dr. Sarah Hassan"
    assert f["specialty"] == "Neurology" and f["branch"] == "Cairo"
    assert f["hospital"] == "Wafa Health Group - Cairo Branch"
    assert f["doctor_id"].startswith("DOC-") and f["branch_id"] == "BR-01" and f["hospital_id"] == "HG-01"


def test_book_arabic_input(tools):
    out = tools.execute("book_appointment", {"doctor_name": "د. سارة", "specialization": "المخ والأعصاب", "branch": "القاهرة"})
    assert out.resolved and out.final["doctor_name"] == "Dr. Sarah Hassan"


def test_book_ambiguous_name_asks_to_choose(tools):
    out = tools.execute("book_appointment", {"doctor_name": "Sarah"})
    assert not out.resolved
    assert out.feedback["status"] == "multiple_doctors_match"
    assert len(out.feedback["options"]) == 2


def test_book_without_doctor_asks_to_choose_even_if_only_one(tools):
    out = tools.execute("book_appointment", {"specialization": "Dermatology", "branch": "Alexandria"})
    assert not out.resolved and out.feedback["status"] == "choose_doctor"
    assert [d["name"] for d in out.feedback["options"]] == ["Dr. Rasha Kandil"]


def test_book_without_doctor_lists_all_options(tools):
    out = tools.execute("book_appointment", {"specialization": "Cardiology", "branch": "Cairo"})
    assert out.feedback["status"] == "choose_doctor" and len(out.feedback["options"]) == 2


def test_book_after_choosing_doctor_resolves(tools):
    out = tools.execute("book_appointment", {"doctor_name": "Rasha", "specialization": "Dermatology", "branch": "Alexandria"})
    assert out.resolved and out.final["doctor_name"] == "Dr. Rasha Kandil"


def test_no_phone_numbers_or_hotline_in_payloads(tools, hospital):
    out = tools.execute("book_appointment", {"doctor_name": "Sarah Hassan"})
    assert "branch_phone" not in out.final
    assert all("phone" not in b for b in hospital.branches)
    assert all(b["country"] == "Egypt" for b in hospital.branches)


def test_book_specialty_needs_branch(tools):
    out = tools.execute("book_appointment", {"specialization": "Cardiology"})
    assert not out.resolved and out.feedback["status"] == "need_branch"


def test_book_specialty_not_at_branch(tools):
    out = tools.execute("book_appointment", {"specialization": "Neurology", "branch": "Assiut"})
    assert not out.resolved
    assert out.feedback["status"] == "specialization_not_offered_at_branch"
    assert "Cairo" in out.feedback["branches_offering_it"]


def test_book_doctor_details_mismatch(tools):
    out = tools.execute("book_appointment", {"doctor_name": "Sarah Hassan", "specialization": "Dermatology"})
    assert not out.resolved and out.feedback["status"] == "doctor_details_mismatch"


def test_book_nothing_known(tools):
    out = tools.execute("book_appointment", {})
    assert not out.resolved and out.feedback["status"] == "need_more_information"


def test_book_preferred_day(tools):
    out = tools.execute("book_appointment", {"doctor_name": "Khalid Al-Mansouri", "preferred_day": "monday"})
    assert out.resolved
    assert out.final["preferred_day"] == "Monday"
    assert isinstance(out.final["preferred_day_available"], bool)


def test_list_doctors(tools):
    out = tools.execute("list_doctors", {"specialization": "cardiologists", "branch": "Mansoura"})
    assert out.resolved
    assert {d["name"] for d in out.final["doctors"]} == {"Dr. Khalid Al-Mansouri", "Dr. Layla Nasser"}
    assert out.final["action"] == "list_doctors" and out.final["specialty"] == "Cardiology"


def test_list_specializations(tools):
    out = tools.execute("list_specializations", {"branch": "Alexandria"})
    assert out.resolved
    assert {"Cardiology", "Neurology", "Orthopedics", "Dermatology"} <= set(out.final["specializations"])


def test_list_branches_by_specialty(tools):
    out = tools.execute("list_branches", {"specialization": "Psychiatry"})
    assert {b["city"] for b in out.final["branches"]} == {"Cairo", "Mansoura"}


def test_unknown_branch_feedback(tools):
    out = tools.execute("list_doctors", {"branch": "Dubai"})
    assert not out.resolved and out.feedback["status"] == "branch_not_found"


def test_doctor_info(tools):
    out = tools.execute("doctor_info", {"doctor_name": "Layla Nasser"})
    assert out.resolved and out.final["doctor"]["specialty"] == "Cardiology"


def test_list_branches_unknown_city_says_no_branch(tools):
    out = tools.execute("list_branches", {"city": "Riyadh"})
    assert not out.resolved and out.feedback["status"] == "no_branch_in_city"
    assert out.feedback["country"] == "Egypt" and "Cairo" in out.feedback["available_branches"]


def test_list_branches_known_city_returns_that_branch(tools):
    out = tools.execute("list_branches", {"city": "المنصورة"})
    assert out.resolved and [b["city"] for b in out.final["branches"]] == ["Mansoura"]


def test_list_branches_country_name_is_not_a_city(tools):
    out = tools.execute("list_branches", {"city": "Egypt"})
    assert out.resolved and len(out.final["branches"]) == 5


def test_list_branches_city_without_the_specialization(tools):
    out = tools.execute("list_branches", {"city": "Giza", "specialization": "Psychiatry"})
    assert out.feedback["status"] == "specialization_not_offered_at_branch"


def test_optional_tool_fields_accept_null(tools):
    from app.tools import TOOL_SCHEMAS
    for schema in TOOL_SCHEMAS:
        params = schema["function"]["parameters"]
        for name, prop in params["properties"].items():
            if name not in params["required"]:
                assert "null" in prop["type"], (schema["function"]["name"], name)
    assert tools.execute("list_branches", {"city": None, "specialization": None}).resolved
