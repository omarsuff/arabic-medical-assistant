"""Hospital data access: branches, specializations, doctors, and fuzzy matching.

Users refer to things loosely ("Dr. Sarah", "the heart doctors", "المنصورة",
"Alex branch"), so every lookup goes through a forgiving matcher that works on
normalized Arabic and English text and returns verified records with IDs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .text_utils import normalize, tokens

MATCH_THRESHOLD = 80

# Everyday words people use for each specialization, in English and Arabic.
SPECIALIZATION_ALIASES: dict[str, list[str]] = {
    "SPC-01": ["internal medicine", "internist", "general medicine", "general practitioner", "gp", "family medicine", "باطنة", "باطنه", "باطني", "طب عام", "ممارس عام"],
    "SPC-02": ["cardiology", "cardiologist", "cardiologists", "heart", "heart doctor", "قلب", "القلب", "امراض القلب", "دكتور قلب"],
    "SPC-03": ["neurology", "neurologist", "neurologists", "nerves", "brain", "مخ واعصاب", "اعصاب", "المخ والاعصاب", "مخ"],
    "SPC-04": ["orthopedics", "orthopaedics", "orthopedic", "orthopedist", "bones", "bone doctor", "joints", "عظام", "العظام", "دكتور عظام"],
    "SPC-05": ["dermatology", "dermatologist", "dermatologists", "skin", "skin doctor", "جلدية", "جلديه", "الجلدية", "جلد", "امراض جلدية"],
    "SPC-06": ["pediatrics", "paediatrics", "pediatrician", "pediatricians", "children", "kids", "child doctor", "اطفال", "الاطفال", "طب الاطفال", "دكتور اطفال"],
    "SPC-07": ["ent", "ear nose and throat", "ear nose throat", "otolaryngology", "ear", "nose", "throat", "انف واذن", "انف واذن وحنجرة", "الانف والاذن والحنجرة", "انف واذن وحنجره"],
    "SPC-08": ["ophthalmology", "ophthalmologist", "eye", "eyes", "eye doctor", "عيون", "العيون", "رمد", "دكتور عيون"],
    "SPC-09": ["gastroenterology", "gastroenterologist", "gastro", "digestive", "stomach", "جهاز هضمي", "الجهاز الهضمي", "باطنة وجهاز هضمي", "معدة"],
    "SPC-10": ["obstetrics and gynecology", "obstetrics & gynecology", "gynecology", "gynaecology", "gynecologist", "obgyn", "ob/gyn", "women's health", "نسا وتوليد", "نساء وتوليد", "النساء والتوليد", "امراض نساء"],
    "SPC-11": ["pulmonology", "pulmonologist", "chest", "lungs", "respiratory", "chest doctor", "صدر", "صدرية", "امراض صدرية", "الامراض الصدرية", "دكتور صدر"],
    "SPC-12": ["urology", "urologist", "urinary", "kidney", "مسالك", "مسالك بولية", "المسالك البولية", "كلى"],
    "SPC-13": ["endocrinology", "endocrinologist", "diabetes", "diabetes doctor", "thyroid", "hormones", "غدد", "غدد صماء", "سكر", "سكري", "الغدد الصماء والسكر"],
    "SPC-14": ["psychiatry", "psychiatrist", "mental health", "psychologist", "نفسي", "طب نفسي", "الطب النفسي", "دكتور نفسي", "نفسية"],
}

BRANCH_ALIASES: dict[str, list[str]] = {
    "BR-01": ["cairo", "nasr city", "القاهره", "القاهرة", "مدينه نصر", "مصر"],
    "BR-02": ["giza", "sheikh zayed", "zayed", "الجيزه", "الجيزة", "الشيخ زايد", "زايد"],
    "BR-03": ["alexandria", "alex", "smouha", "الاسكندريه", "الإسكندرية", "اسكندريه", "سموحه"],
    "BR-04": ["mansoura", "mansura", "el mansoura", "dakahlia", "المنصوره", "المنصورة", "منصوره", "الدقهليه"],
    "BR-05": ["assiut", "asyut", "assuit", "asiut", "اسيوط", "أسيوط", "سيوط"],
}


def _best_alias_score(query: str, candidates: list[str]) -> float:
    q = normalize(query)
    if not q:
        return 0.0
    best = 0.0
    for c in candidates:
        n = normalize(c)
        if not n:
            continue
        if q == n:
            return 100.0
        # Full-string similarity, plus token-set to allow extra words ("Cairo branch").
        score = max(fuzz.ratio(q, n), fuzz.token_set_ratio(q, n) if len(n) > 3 else 0)
        best = max(best, score)
    return best


def name_score(query: str, full_name: str) -> float:
    """How well a (possibly partial) name matches a full name, 0-100.

    Every word the user typed must match some word of the name: "Sarah" matches
    "Dr. Sarah Hassan" perfectly, "Sara Hasan" closely, "Ahmed" not "Mahmoud".
    """
    q_tokens = tokens(query)
    n_tokens = tokens(full_name)
    if not q_tokens or not n_tokens:
        return 0.0
    per_token = []
    for qt in q_tokens:
        best = 0.0
        for nt in n_tokens:
            s = fuzz.ratio(qt, nt)
            # "mansouri" vs "almansouri" / "منصوري" vs "المنصوري"
            if nt.startswith(("al", "ال")) and len(nt) > 3:
                s = max(s, fuzz.ratio(qt, nt[2:]))
            best = max(best, s)
        per_token.append(best)
    return sum(per_token) / len(per_token)


class HospitalData:
    def __init__(self, data: dict[str, Any]):
        self.group: dict[str, Any] = data["group"]
        self.specializations: list[dict] = data["specializations"]
        self.branches: list[dict] = data["branches"]
        self.doctors: list[dict] = data["doctors"]
        self.spec_by_id = {s["id"]: s for s in self.specializations}
        self.branch_by_id = {b["id"]: b for b in self.branches}
        self.doctor_by_id = {d["id"]: d for d in self.doctors}

    @classmethod
    def load(cls, path: Path) -> "HospitalData":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---------- matching ----------

    def find_branch(self, query: str | None) -> dict | None:
        if not query:
            return None
        q = query.strip()
        if q.upper() in self.branch_by_id:
            return self.branch_by_id[q.upper()]
        scored = []
        for b in self.branches:
            names = [b["city_en"], b["city_ar"], b["name_en"], b["name_ar"], *BRANCH_ALIASES.get(b["id"], [])]
            scored.append((_best_alias_score(q, names), b))
        score, best = max(scored, key=lambda x: x[0])
        return best if score >= MATCH_THRESHOLD else None

    def _mentioned(self, text: str, records: list[dict], names_of) -> dict | None:
        """The single record whose name or alias appears as a word in `text` (None if 0 or several)."""
        t = normalize(text)
        found = {}
        for r in records:
            for name in names_of(r):
                n = normalize(name)
                # Optional Arabic article before the word: "النفسي" contains "نفسي".
                if len(n) >= 3 and re.search(rf"(?<!\w)(ال)?{re.escape(n)}(?!\w)", t):
                    found[r["id"]] = r
                    break
        return next(iter(found.values())) if len(found) == 1 else None

    def specialization_mentioned(self, text: str) -> dict | None:
        """A specialization named in free text ("which branches have psychiatry?"), if exactly one."""
        return self._mentioned(text, self.specializations,
                               lambda s: [s["name_en"], s["name_ar"], *SPECIALIZATION_ALIASES.get(s["id"], [])])

    def branch_mentioned(self, text: str) -> dict | None:
        """A branch named in free text ("doctors in Mansoura"), if exactly one."""
        return self._mentioned(text, self.branches,
                               lambda b: [b["city_en"], b["city_ar"], *BRANCH_ALIASES.get(b["id"], [])])

    def find_specialization(self, query: str | None) -> dict | None:
        if not query:
            return None
        q = query.strip()
        if q.upper() in self.spec_by_id:
            return self.spec_by_id[q.upper()]
        scored = []
        for s in self.specializations:
            names = [s["name_en"], s["name_ar"], *SPECIALIZATION_ALIASES.get(s["id"], [])]
            scored.append((_best_alias_score(q, names), s))
        score, best = max(scored, key=lambda x: x[0])
        return best if score >= MATCH_THRESHOLD else None

    def match_doctors(self, name: str, doctors: list[dict] | None = None) -> list[tuple[float, dict]]:
        """Doctors whose name matches `name`, best first."""
        pool = self.doctors if doctors is None else doctors
        scored = []
        for d in pool:
            s = max(name_score(name, d["name_en"]), name_score(name, d["name_ar"]))
            if s >= MATCH_THRESHOLD:
                scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        if scored:
            top = scored[0][0]
            # Keep only the clear leaders, so "Sarah Hassan" doesn't also return "Sarah Adel".
            scored = [x for x in scored if x[0] >= top - 5]
        return scored

    # ---------- queries ----------

    def doctors_where(self, branch_id: str | None = None, spec_id: str | None = None) -> list[dict]:
        return [
            d for d in self.doctors
            if (branch_id is None or d["branch_id"] == branch_id)
            and (spec_id is None or d["specialization_id"] == spec_id)
        ]

    def branches_offering(self, spec_id: str) -> list[dict]:
        return [b for b in self.branches if spec_id in b["specialization_ids"]]

    def hospital_label(self, branch: dict) -> str:
        return f"{self.group['name_en']} - {branch['city_en']} Branch"

    # ---------- views (what the API returns) ----------

    def doctor_view(self, d: dict) -> dict:
        spec = self.spec_by_id[d["specialization_id"]]
        branch = self.branch_by_id[d["branch_id"]]
        return {
            "id": d["id"],
            "name": d["name_en"],
            "name_ar": d["name_ar"],
            "specialty": spec["name_en"],
            "specialty_ar": spec["name_ar"],
            "specialty_id": spec["id"],
            "branch": branch["city_en"],
            "branch_id": branch["id"],
            "title": d["title"],
            "years_experience": d["years_experience"],
            "available_days": d["available_days"],
        }

    def branch_view(self, b: dict) -> dict:
        return {
            "id": b["id"],
            "name": b["name_en"],
            "name_ar": b["name_ar"],
            "city": b["city_en"],
            "city_ar": b["city_ar"],
            "country": b["country"],
            "address": b["address"],
            "specializations": [self.spec_by_id[s]["name_en"] for s in b["specialization_ids"]],
        }

    def spec_view(self, s: dict) -> dict:
        return {"id": s["id"], "name": s["name_en"], "name_ar": s["name_ar"], "description": s["description_en"]}

    def overview_for_prompt(self) -> str:
        """Compact description of the group used in the system prompt."""
        lines = [
            f"Hospital group: {self.group['name_en']} ({self.group['name_ar']}), id {self.group['id']}.",
            f"All branches are in {self.group['country']}. Emergency ambulance in Egypt: {self.group['emergency_number']} "
            "(the national public number, not a hospital line).",
            "The hospital has no phone hotline in this system: never give out or invent any phone number other than 123.",
            "Branches and the specializations each one offers:",
        ]
        for b in self.branches:
            specs = ", ".join(self.spec_by_id[s]["name_en"] for s in b["specialization_ids"])
            lines.append(f"- {b['city_en']} / {b['city_ar']} ({b['country']}, id {b['id']}): {specs}")
        lines.append("All specializations (English / Arabic): " + "; ".join(
            f"{s['name_en']} / {s['name_ar']}" for s in self.specializations))
        return "\n".join(lines)
