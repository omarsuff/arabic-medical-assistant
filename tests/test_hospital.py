import pytest


@pytest.mark.parametrize("query,city", [
    ("Cairo", "Cairo"), ("cairo branch", "Cairo"), ("Alex", "Alexandria"), ("المنصورة", "Mansoura"),
    ("أسيوط", "Assiut"), ("Sheikh Zayed", "Giza"), ("BR-04", "Mansoura"),
])
def test_find_branch(hospital, query, city):
    assert hospital.find_branch(query)["city_en"] == city


def test_unknown_branch(hospital):
    assert hospital.find_branch("Dubai") is None


@pytest.mark.parametrize("query,name", [
    ("Neurology", "Neurology"), ("cardiologists", "Cardiology"), ("heart doctor", "Cardiology"),
    ("قلب", "Cardiology"), ("أطفال", "Pediatrics"), ("skin", "Dermatology"), ("العظام", "Orthopedics"),
    ("المخ والأعصاب", "Neurology"), ("ENT", "ENT"),
])
def test_find_specialization(hospital, query, name):
    assert hospital.find_specialization(query)["name_en"] == name


@pytest.mark.parametrize("query,expected", [
    ("Sarah Hassan", ["Dr. Sarah Hassan"]),
    ("sara hasan", ["Dr. Sarah Hassan"]),
    ("Khalid Mansouri", ["Dr. Khalid Al-Mansouri"]),
    ("ليلى ناصر", ["Dr. Layla Nasser"]),
    ("د. خالد المنصوري", ["Dr. Khalid Al-Mansouri"]),
])
def test_match_doctor_unique(hospital, query, expected):
    assert [d["name_en"] for _, d in hospital.match_doctors(query)] == expected


def test_partial_name_is_ambiguous(hospital):
    names = {d["name_en"] for _, d in hospital.match_doctors("Dr. Sarah")}
    assert names == {"Dr. Sarah Hassan", "Dr. Sarah Adel"}


def test_unknown_doctor(hospital):
    assert hospital.match_doctors("Dr. Nobody Here") == []


def test_dataset_integrity(hospital):
    for d in hospital.doctors:
        branch = hospital.branch_by_id[d["branch_id"]]
        assert d["specialization_id"] in branch["specialization_ids"]
    ids = [d["id"] for d in hospital.doctors]
    assert len(ids) == len(set(ids))
