"""Generate the fictional hospital-group test dataset -> data/hospital.json.

The task allows AI-generated test data. Every name, branch and doctor below is
invented. The script is deterministic, so running it again gives the same file.

All branches are in Egypt. No phone numbers are generated: invented numbers could
belong to real people or businesses. The only number in the data is Egypt's real
public ambulance number (123), used for emergency advice.

    python scripts/generate_hospital_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "hospital.json"

GROUP = {
    "id": "HG-01",
    "name_en": "Wafa Health Group",
    "name_ar": "مجموعة وفاء الصحية",
    "tagline_en": "Care you can trust, close to home.",
    "tagline_ar": "رعاية تثق بها، قريبة منك.",
    "country": "Egypt",
    # Egypt's national ambulance number (public, real). Not a hospital line.
    "emergency_number": "123",
}

# id, name_en, name_ar, description_en
SPECIALIZATIONS = [
    ("SPC-01", "Internal Medicine", "الباطنة", "General adult medicine: fever, infections, fatigue, chronic disease follow-up."),
    ("SPC-02", "Cardiology", "أمراض القلب", "Heart and blood vessels: chest pain, palpitations, high blood pressure."),
    ("SPC-03", "Neurology", "المخ والأعصاب", "Brain and nerves: headaches, migraine, dizziness, numbness, seizures."),
    ("SPC-04", "Orthopedics", "العظام", "Bones, joints and muscles: back pain, fractures, sports injuries."),
    ("SPC-05", "Dermatology", "الجلدية", "Skin, hair and nails: rashes, acne, eczema, allergies."),
    ("SPC-06", "Pediatrics", "طب الأطفال", "Children's health from newborns to teenagers."),
    ("SPC-07", "ENT", "الأنف والأذن والحنجرة", "Ear, nose and throat: sore throat, sinusitis, ear pain, hearing."),
    ("SPC-08", "Ophthalmology", "طب العيون", "Eyes and vision: red eye, blurred vision, eye strain."),
    ("SPC-09", "Gastroenterology", "الجهاز الهضمي", "Stomach and digestion: abdominal pain, reflux, diarrhea, constipation."),
    ("SPC-10", "Obstetrics & Gynecology", "النساء والتوليد", "Women's health, pregnancy and childbirth."),
    ("SPC-11", "Pulmonology", "الأمراض الصدرية", "Lungs and breathing: cough, asthma, shortness of breath."),
    ("SPC-12", "Urology", "المسالك البولية", "Kidneys and urinary tract: burning urination, kidney stones."),
    ("SPC-13", "Endocrinology", "الغدد الصماء والسكر", "Hormones and metabolism: diabetes, thyroid problems."),
    ("SPC-14", "Psychiatry", "الطب النفسي", "Mental health: anxiety, depression, sleep problems."),
]

# id, city_en, city_ar, name_en, name_ar, address, specialization ids
BRANCHES = [
    ("BR-01", "Cairo", "القاهرة", "Wafa Hospital - Cairo (Nasr City)", "مستشفى وفاء - القاهرة (مدينة نصر)",
     "Abbas El Akkad St, Nasr City, Cairo",
     ["SPC-01", "SPC-02", "SPC-03", "SPC-04", "SPC-05", "SPC-06", "SPC-07", "SPC-08", "SPC-09", "SPC-10", "SPC-11", "SPC-12", "SPC-13", "SPC-14"]),
    ("BR-02", "Giza", "الجيزة", "Wafa Hospital - Giza (Sheikh Zayed)", "مستشفى وفاء - الجيزة (الشيخ زايد)",
     "Central Axis, Sheikh Zayed City, Giza",
     ["SPC-01", "SPC-02", "SPC-04", "SPC-06", "SPC-08", "SPC-09", "SPC-10", "SPC-13"]),
    ("BR-03", "Alexandria", "الإسكندرية", "Wafa Hospital - Alexandria (Smouha)", "مستشفى وفاء - الإسكندرية (سموحة)",
     "Victor Emmanuel Sq, Smouha, Alexandria",
     ["SPC-01", "SPC-02", "SPC-03", "SPC-04", "SPC-05", "SPC-07", "SPC-12"]),
    ("BR-04", "Mansoura", "المنصورة", "Wafa Hospital - Mansoura", "مستشفى وفاء - المنصورة",
     "El Gomhoreya St, Mansoura, Dakahlia",
     ["SPC-01", "SPC-02", "SPC-03", "SPC-04", "SPC-05", "SPC-06", "SPC-09", "SPC-10", "SPC-11", "SPC-13", "SPC-14"]),
    ("BR-05", "Assiut", "أسيوط", "Wafa Hospital - Assiut", "مستشفى وفاء - أسيوط",
     "El Gomhoreya St, Assiut",
     ["SPC-01", "SPC-02", "SPC-06", "SPC-07", "SPC-08", "SPC-10", "SPC-11", "SPC-12"]),
]

# name_en, name_ar, specialization id, branch id, title, years of experience
DOCTORS = [
    # Cairo
    ("Dr. Ahmed Fathy", "د. أحمد فتحي", "SPC-01", "BR-01", "Consultant", 18),
    ("Dr. Mona El-Sayed", "د. منى السيد", "SPC-02", "BR-01", "Consultant", 21),
    ("Dr. Karim Abdelrahman", "د. كريم عبد الرحمن", "SPC-02", "BR-01", "Specialist", 9),
    ("Dr. Sarah Hassan", "د. سارة حسن", "SPC-03", "BR-01", "Consultant", 15),
    ("Dr. Tarek Mostafa", "د. طارق مصطفى", "SPC-03", "BR-01", "Specialist", 8),
    ("Dr. Hany Gaber", "د. هاني جابر", "SPC-04", "BR-01", "Consultant", 20),
    ("Dr. Sarah Adel", "د. سارة عادل", "SPC-05", "BR-01", "Specialist", 7),
    ("Dr. Nadia Fouad", "د. نادية فؤاد", "SPC-06", "BR-01", "Consultant", 19),
    ("Dr. Omar Shawky", "د. عمر شوقي", "SPC-07", "BR-01", "Specialist", 10),
    ("Dr. Rania Samir", "د. رانيا سمير", "SPC-08", "BR-01", "Consultant", 14),
    ("Dr. Mahmoud Ezzat", "د. محمود عزت", "SPC-09", "BR-01", "Consultant", 17),
    ("Dr. Heba Mansour", "د. هبة منصور", "SPC-10", "BR-01", "Consultant", 16),
    ("Dr. Youssef Kamal", "د. يوسف كمال", "SPC-11", "BR-01", "Specialist", 11),
    ("Dr. Amr Lotfy", "د. عمرو لطفي", "SPC-12", "BR-01", "Consultant", 22),
    ("Dr. Dina Ragab", "د. دينا رجب", "SPC-13", "BR-01", "Specialist", 9),
    ("Dr. Mostafa Helmy", "د. مصطفى حلمي", "SPC-14", "BR-01", "Consultant", 13),
    # Giza
    ("Dr. Ola Badr", "د. علا بدر", "SPC-01", "BR-02", "Specialist", 8),
    ("Dr. Sherif Nabil", "د. شريف نبيل", "SPC-02", "BR-02", "Consultant", 19),
    ("Dr. Wael Hamdy", "د. وائل حمدي", "SPC-04", "BR-02", "Specialist", 10),
    ("Dr. Mai Ashraf", "د. مي أشرف", "SPC-06", "BR-02", "Specialist", 7),
    ("Dr. Hossam Zaki", "د. حسام زكي", "SPC-08", "BR-02", "Consultant", 15),
    ("Dr. Ingy Farouk", "د. إنجي فاروق", "SPC-09", "BR-02", "Specialist", 9),
    ("Dr. Salma Wahba", "د. سلمى وهبة", "SPC-10", "BR-02", "Consultant", 18),
    ("Dr. Bassem Ramzy", "د. باسم رمزي", "SPC-13", "BR-02", "Consultant", 16),
    # Alexandria
    ("Dr. Ayman Soliman", "د. أيمن سليمان", "SPC-01", "BR-03", "Consultant", 20),
    ("Dr. Ghada Hafez", "د. غادة حافظ", "SPC-02", "BR-03", "Specialist", 11),
    ("Dr. Islam Ashour", "د. إسلام عاشور", "SPC-03", "BR-03", "Consultant", 14),
    ("Dr. Nermeen Saad", "د. نرمين سعد", "SPC-04", "BR-03", "Specialist", 8),
    ("Dr. Rasha Kandil", "د. رشا قنديل", "SPC-05", "BR-03", "Consultant", 17),
    ("Dr. Mohamed Elsherbiny", "د. محمد الشربيني", "SPC-07", "BR-03", "Specialist", 12),
    ("Dr. Adel Abouzeid", "د. عادل أبو زيد", "SPC-12", "BR-03", "Consultant", 23),
    # Mansoura
    ("Dr. Hesham Abdelaziz", "د. هشام عبد العزيز", "SPC-01", "BR-04", "Consultant", 16),
    ("Dr. Khalid Al-Mansouri", "د. خالد المنصوري", "SPC-02", "BR-04", "Consultant", 22),
    ("Dr. Layla Nasser", "د. ليلى ناصر", "SPC-02", "BR-04", "Specialist", 10),
    ("Dr. Ashraf Mokhtar", "د. أشرف مختار", "SPC-03", "BR-04", "Consultant", 18),
    ("Dr. Ramy Saleh", "د. رامي صالح", "SPC-04", "BR-04", "Specialist", 9),
    ("Dr. Nourhan Essam", "د. نورهان عصام", "SPC-05", "BR-04", "Specialist", 8),
    ("Dr. Reem Abdallah", "د. ريم عبد الله", "SPC-06", "BR-04", "Consultant", 15),
    ("Dr. Samy Barakat", "د. سامي بركات", "SPC-09", "BR-04", "Consultant", 19),
    ("Dr. Hala Mahmoud", "د. هالة محمود", "SPC-10", "BR-04", "Consultant", 17),
    ("Dr. Maged Tawfik", "د. ماجد توفيق", "SPC-11", "BR-04", "Specialist", 11),
    ("Dr. Sameh Elnaggar", "د. سامح النجار", "SPC-13", "BR-04", "Consultant", 20),
    ("Dr. Lamia Fawzy", "د. لمياء فوزي", "SPC-14", "BR-04", "Specialist", 9),
    # Assiut
    ("Dr. Hassan Bakr", "د. حسن بكر", "SPC-01", "BR-05", "Specialist", 10),
    ("Dr. Waleed Hegazy", "د. وليد حجازي", "SPC-02", "BR-05", "Consultant", 21),
    ("Dr. Amal Ghoneim", "د. آمال غنيم", "SPC-06", "BR-05", "Specialist", 8),
    ("Dr. Ziad Ibrahim", "د. زياد إبراهيم", "SPC-07", "BR-05", "Consultant", 16),
    ("Dr. Afnan Hamed", "د. أفنان حامد", "SPC-08", "BR-05", "Specialist", 7),
    ("Dr. Maha Sabry", "د. مها صبري", "SPC-10", "BR-05", "Consultant", 18),
    ("Dr. Ramadan Shaker", "د. رمضان شاكر", "SPC-11", "BR-05", "Consultant", 14),
    ("Dr. Fady Gerges", "د. فادي جرجس", "SPC-12", "BR-05", "Specialist", 9),
]

DAY_PATTERNS = [
    ["Sunday", "Tuesday", "Thursday"],
    ["Saturday", "Monday", "Wednesday"],
    ["Sunday", "Monday", "Wednesday"],
    ["Saturday", "Tuesday", "Thursday"],
]


def build() -> dict:
    specs = [
        {"id": sid, "name_en": en, "name_ar": ar, "description_en": desc}
        for sid, en, ar, desc in SPECIALIZATIONS
    ]
    branches = [
        {
            "id": bid, "city_en": city_en, "city_ar": city_ar,
            "name_en": name_en, "name_ar": name_ar, "country": "Egypt",
            "address": address, "specialization_ids": spec_ids,
        }
        for bid, city_en, city_ar, name_en, name_ar, address, spec_ids in BRANCHES
    ]
    offered = {b["id"]: set(b["specialization_ids"]) for b in branches}
    doctors = []
    for i, (name_en, name_ar, spec_id, branch_id, title, years) in enumerate(DOCTORS, start=1):
        assert spec_id in offered[branch_id], f"{name_en}: {spec_id} not offered at {branch_id}"
        doctors.append({
            "id": f"DOC-{i:03d}",
            "name_en": name_en,
            "name_ar": name_ar,
            "specialization_id": spec_id,
            "branch_id": branch_id,
            "title": title,
            "years_experience": years,
            "languages": ["Arabic", "English"],
            "available_days": DAY_PATTERNS[i % len(DAY_PATTERNS)],
        })
    # Every specialization a branch offers must have at least one doctor there.
    for b in branches:
        for sid in b["specialization_ids"]:
            assert any(d["branch_id"] == b["id"] and d["specialization_id"] == sid for d in doctors), (b["id"], sid)
    return {"group": GROUP, "specializations": specs, "branches": branches, "doctors": doctors}


if __name__ == "__main__":
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT} ({len(data['branches'])} branches, {len(data['specializations'])} specializations, {len(data['doctors'])} doctors)")
