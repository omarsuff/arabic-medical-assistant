"""Tools the LLM can call for action requests.

The LLM only decides *which* action the user wants and extracts the loose
arguments ("Dr. Sarah", "neuro", "Cairo"). The code below resolves them
against the real hospital data. The structured response is therefore always
built from verified records (with IDs), never invented by the model.

A tool call ends in one of two ways:
  * resolved      -> `final` holds the action JSON returned to the user as-is.
  * unresolved    -> `final` is None and `feedback` explains what is missing or
                     ambiguous; the LLM then asks the user a clarifying question.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .hospital import HospitalData
from .text_utils import normalize

ACTION_BOOK = "book_appointment"
ACTION_LIST_DOCTORS = "list_doctors"
ACTION_LIST_SPECIALIZATIONS = "list_specializations"
ACTION_LIST_BRANCHES = "list_branches"
ACTION_DOCTOR_INFO = "doctor_info"


def _fn(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    # Optional fields also accept null: some models send "city": null instead of leaving it out,
    # and strict providers (e.g. Groq) reject the whole call if the schema does not allow that.
    properties = {k: v if k in (required or []) else {**v, "type": [v["type"], "null"]}
                  for k, v in properties.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


_COUNTRY_NAMES = {"egypt", "مصر"}

_BRANCH = {"type": "string", "description": "Branch city or name as the user said it, e.g. 'Cairo', 'المنصورة', 'Alex'."}
_SPEC = {"type": "string", "description": "Medical specialization as the user said it or as you recommended it, e.g. 'Neurology', 'heart doctor', 'جلدية'."}
_DOCTOR = {"type": "string", "description": "Doctor name as the user said it, full or partial, e.g. 'Dr. Sarah', 'خالد المنصوري'."}

TOOL_SCHEMAS: list[dict] = [
    _fn(ACTION_BOOK,
        "The user wants to book / reserve / schedule an appointment (including saying 'yes' to your booking "
        "offer, or answering a clarifying question about a booking). Call it immediately, even with only a "
        "partial doctor name. Pass whatever doctor, specialization and branch are known from the WHOLE "
        "conversation; leave out what is unknown. The system verifies them against hospital records and "
        "reports any ambiguity.",
        {"doctor_name": _DOCTOR, "specialization": _SPEC, "branch": _BRANCH,
         "preferred_day": {"type": "string", "description": "Preferred day if the user mentioned one, in English, e.g. 'Sunday'."}}),
    _fn(ACTION_LIST_DOCTORS,
        "The user wants to find or see doctors, optionally filtered by specialization and/or branch "
        "(e.g. 'who are the cardiologists in Mansoura?', 'doctors in Cairo').",
        {"specialization": _SPEC, "branch": _BRANCH}),
    _fn(ACTION_DOCTOR_INFO,
        "The user asks about a specific doctor by name (who they are, their specialty, where they work, which days).",
        {"doctor_name": _DOCTOR}, ["doctor_name"]),
    _fn(ACTION_LIST_SPECIALIZATIONS,
        "The user asks which specializations / departments / clinics are available, at one branch or across the group.",
        {"branch": _BRANCH}),
    _fn(ACTION_LIST_BRANCHES,
        "The user asks about the hospital's branches / locations / addresses, optionally which branches offer a "
        "specialization, or whether there is a branch in a particular city.",
        {"specialization": _SPEC,
         "city": {"type": "string", "description": "City or area the user asked about, e.g. 'Riyadh', 'Cairo', "
                  "'المنصورة'. Pass it even if it may not be one of our branches; the system checks it."}}),
]


@dataclass
class ToolOutcome:
    final: dict | None = None
    feedback: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved(self) -> bool:
        return self.final is not None


class HospitalTools:
    def __init__(self, data: HospitalData):
        self.h = data

    def execute(self, name: str, args: dict) -> ToolOutcome:
        handler = {
            ACTION_BOOK: self.book_appointment,
            ACTION_LIST_DOCTORS: self.list_doctors,
            ACTION_DOCTOR_INFO: self.doctor_info,
            ACTION_LIST_SPECIALIZATIONS: self.list_specializations,
            ACTION_LIST_BRANCHES: self.list_branches,
        }.get(name)
        if handler is None:
            return ToolOutcome(feedback={"error": f"Unknown tool {name}"})
        clean = {k: v.strip() for k, v in (args or {}).items() if isinstance(v, str) and v.strip()}
        return handler(**clean)

    # ---------- helpers ----------

    def _branch_names(self) -> list[str]:
        return [b["city_en"] for b in self.h.branches]

    def _resolve_branch(self, branch: str | None) -> tuple[dict | None, ToolOutcome | None]:
        if not branch:
            return None, None
        b = self.h.find_branch(branch)
        if b is None:
            return None, ToolOutcome(feedback={
                "status": "branch_not_found", "requested_branch": branch,
                "available_branches": self._branch_names(),
                "instruction": "Tell the user we have no such branch and list the available ones.",
            })
        return b, None

    def _resolve_spec(self, spec: str | None) -> tuple[dict | None, ToolOutcome | None]:
        if not spec:
            return None, None
        s = self.h.find_specialization(spec)
        if s is None:
            return None, ToolOutcome(feedback={
                "status": "specialization_not_found", "requested_specialization": spec,
                "available_specializations": [x["name_en"] for x in self.h.specializations],
                "instruction": "Tell the user we don't offer that specialization and list what we do offer.",
            })
        return s, None

    def _spec_not_at_branch(self, s: dict, b: dict) -> ToolOutcome:
        return ToolOutcome(feedback={
            "status": "specialization_not_offered_at_branch",
            "specialization": s["name_en"], "branch": b["city_en"],
            "branches_offering_it": [x["city_en"] for x in self.h.branches_offering(s["id"])],
            "instruction": "Explain this and suggest one of the branches that offers it.",
        })

    # ---------- tools ----------

    def book_appointment(self, doctor_name: str | None = None, specialization: str | None = None,
                         branch: str | None = None, preferred_day: str | None = None) -> ToolOutcome:
        b, err = self._resolve_branch(branch)
        if err:
            return err
        s, err = self._resolve_spec(specialization)
        if err:
            return err
        if s and b and s["id"] not in b["specialization_ids"]:
            return self._spec_not_at_branch(s, b)

        pool = self.h.doctors_where(b and b["id"], s and s["id"])

        if doctor_name:
            matches = self.h.match_doctors(doctor_name, pool)
            if not matches:
                # The name may exist, just not with the stated specialty/branch.
                elsewhere = self.h.match_doctors(doctor_name)
                if elsewhere:
                    return ToolOutcome(feedback={
                        "status": "doctor_details_mismatch",
                        "requested": {"doctor_name": doctor_name, "specialization": s and s["name_en"], "branch": b and b["city_en"]},
                        "matching_doctors": [self.h.doctor_view(d) for _, d in elsewhere],
                        "instruction": "The doctor exists but with a different specialty or branch. Tell the user the correct details and ask them to confirm.",
                    })
                return ToolOutcome(feedback={
                    "status": "doctor_not_found", "requested_doctor": doctor_name,
                    "doctors_available_for_criteria": [self.h.doctor_view(d)["name"] for d in pool][:10],
                    "instruction": "Say no doctor by that name was found and suggest the available doctors.",
                })
            candidates = [d for _, d in matches]
        else:
            if not s and not b:
                return ToolOutcome(feedback={
                    "status": "need_more_information",
                    "missing": ["specialization or doctor", "branch"],
                    "available_branches": self._branch_names(),
                    "instruction": "Ask the user which specialty (or doctor) and which branch they want. If you recommended a specialty earlier, propose it.",
                })
            if not b and s:
                offering = self.h.branches_offering(s["id"])
                if len(offering) > 1:
                    return ToolOutcome(feedback={
                        "status": "need_branch", "specialization": s["name_en"],
                        "branches_offering_it": [x["city_en"] for x in offering],
                        "instruction": "Ask which of these branches the user prefers.",
                    })
            # The user hasn't chosen a doctor yet: never pick one for them, even when only one
            # doctor fits. Show the options and let them choose (or confirm).
            if not pool:
                return ToolOutcome(feedback={"status": "no_doctors", "instruction": "No doctor matches; suggest another branch or specialty."})
            return ToolOutcome(feedback={
                "status": "choose_doctor",
                "specialization": s and s["name_en"], "branch": b and b["city_en"],
                "options": [self.h.doctor_view(d) for d in pool],
                "instruction": ("Present these doctors (name, title, years of experience, available days) and ask the "
                                "user which doctor they want. If there is only one, name them and ask the user to "
                                "confirm booking with that doctor. Do not book until the user chooses or confirms."),
            })

        if len(candidates) == 1:
            return ToolOutcome(final=self._booking_payload(candidates[0], preferred_day))
        if not candidates:
            return ToolOutcome(feedback={"status": "no_doctors", "instruction": "No doctor matches; suggest another branch or specialty."})
        return ToolOutcome(feedback={
            "status": "multiple_doctors_match",
            "options": [self.h.doctor_view(d) for d in candidates],
            "instruction": "Ask the user to choose one of these doctors (mention name, specialty, branch, days).",
        })

    def _booking_payload(self, d: dict, preferred_day: str | None) -> dict:
        view = self.h.doctor_view(d)
        branch = self.h.branch_by_id[d["branch_id"]]
        payload = {
            "type": "action",
            "action": ACTION_BOOK,
            "doctor_id": view["id"],
            "doctor_name": view["name"],
            "doctor_name_ar": view["name_ar"],
            "specialty_id": view["specialty_id"],
            "specialty": view["specialty"],
            "branch_id": branch["id"],
            "branch": branch["city_en"],
            "hospital_id": self.h.group["id"],
            "hospital": self.h.hospital_label(branch),
            "branch_address": branch["address"],
            "available_days": view["available_days"],
        }
        if preferred_day:
            day = preferred_day.strip().capitalize()
            payload["preferred_day"] = day
            payload["preferred_day_available"] = day in view["available_days"]
        return payload

    def list_doctors(self, specialization: str | None = None, branch: str | None = None) -> ToolOutcome:
        b, err = self._resolve_branch(branch)
        if err:
            return err
        s, err = self._resolve_spec(specialization)
        if err:
            return err
        if s and b and s["id"] not in b["specialization_ids"]:
            return self._spec_not_at_branch(s, b)
        doctors = self.h.doctors_where(b and b["id"], s and s["id"])
        return ToolOutcome(final={
            "type": "action",
            "action": ACTION_LIST_DOCTORS,
            "specialty": s["name_en"] if s else None,
            "specialty_id": s["id"] if s else None,
            "branch": b["city_en"] if b else None,
            "branch_id": b["id"] if b else None,
            "count": len(doctors),
            "doctors": [
                {k: v for k, v in self.h.doctor_view(d).items() if k in
                 ("id", "name", "name_ar", "specialty", "branch", "branch_id", "title", "years_experience", "available_days")}
                for d in doctors
            ],
        })

    def doctor_info(self, doctor_name: str | None = None) -> ToolOutcome:
        matches = self.h.match_doctors(doctor_name or "")
        if not matches:
            return ToolOutcome(feedback={"status": "doctor_not_found", "requested_doctor": doctor_name,
                                         "instruction": "Say no doctor by that name was found; offer to list doctors by specialty or branch."})
        if len(matches) > 1:
            return ToolOutcome(final={
                "type": "action", "action": ACTION_LIST_DOCTORS,
                "query": doctor_name, "count": len(matches),
                "doctors": [self.h.doctor_view(d) for _, d in matches],
            })
        view = self.h.doctor_view(matches[0][1])
        branch = self.h.branch_by_id[view["branch_id"]]
        return ToolOutcome(final={"type": "action", "action": ACTION_DOCTOR_INFO, "doctor": view,
                                  "hospital": self.h.hospital_label(branch), "hospital_id": self.h.group["id"]})

    def list_specializations(self, branch: str | None = None) -> ToolOutcome:
        b, err = self._resolve_branch(branch)
        if err:
            return err
        specs = [self.h.spec_by_id[s] for s in b["specialization_ids"]] if b else self.h.specializations
        return ToolOutcome(final={
            "type": "action",
            "action": ACTION_LIST_SPECIALIZATIONS,
            "branch": b["city_en"] if b else None,
            "branch_id": b["id"] if b else None,
            "hospital": self.h.hospital_label(b) if b else self.h.group["name_en"],
            "specializations": [s["name_en"] for s in specs],
            "specializations_detail": [self.h.spec_view(s) for s in specs],
        })

    def list_branches(self, specialization: str | None = None, city: str | None = None) -> ToolOutcome:
        s, err = self._resolve_spec(specialization)
        if err:
            return err
        branches = self.h.branches_offering(s["id"]) if s else self.h.branches
        if city and normalize(city) not in _COUNTRY_NAMES:
            b = self.h.find_branch(city)
            if b is None:
                return ToolOutcome(feedback={
                    "status": "no_branch_in_city", "requested_city": city,
                    "available_branches": self._branch_names(), "country": "Egypt",
                    "instruction": "Answer in text: say clearly that we have no branch in that city, "
                                   "that all our branches are in Egypt, and list them. Then offer to help "
                                   "with one of them.",
                })
            if b not in branches:
                return ToolOutcome(feedback={
                    "status": "specialization_not_offered_at_branch", "branch": b["city_en"],
                    "specialization": s["name_en"],
                    "branches_offering_it": [x["city_en"] for x in branches],
                    "instruction": "Tell the user this branch does not offer that specialization and "
                                   "name the branches that do.",
                })
            branches = [b]
        return ToolOutcome(final={
            "type": "action",
            "action": ACTION_LIST_BRANCHES,
            "specialty": s["name_en"] if s else None,
            "hospital": self.h.group["name_en"],
            "hospital_id": self.h.group["id"],
            "branches": [self.h.branch_view(b) for b in branches],
        })
