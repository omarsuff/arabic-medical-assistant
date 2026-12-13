# Manual test flow

This flow tests every requirement in the task PDF through the chat page.

## Setup

1. Start the server and open http://localhost:8000:
   ```powershell
   python -m uvicorn app.main:app --reload
   ```
2. Tick **Show JSON** at the top right, so you see the raw response under each reply.
3. Click **New chat** before each test, so each one starts with no memory.

**How to read each reply:** every response has `"type": "answer"` (medical text) or `"type": "action"` (structured data), never both. That's requirement 4, and it applies to every step below.

---

## Test 1: English conversation with memory and booking (Req 1, 2, 3, 6)

| You type | Expect |
|---|---|
| `I've been having a severe headache and fever for two days, what should I do?` | An English `answer` with self-care advice that **ends with an offer to book** (Internal Medicine). `sources` lists "Headache with fever". |
| `I'm 30 and otherwise healthy. Could it just be the flu?` | It answers **without asking you to repeat your symptoms**, and ends with a booking offer again. |
| `OK, book me at the Cairo branch` | It **does not book yet**. It shows Dr. Ahmed Fathy and asks you to confirm. |
| `Yes, book with him` | An `action`: `book_appointment` with doctor, specialty, branch and the IDs `doctor_id`, `specialty_id`, `branch_id`, `hospital_id`. |

## Test 2: Arabic conversation with dialect and an ambiguous name (Req 1, 2, 6)

| You type | Expect |
|---|---|
| `عندي صداع في نص راسي بييجي كل أسبوع ومعاه غثيان` | An Arabic answer about migraine that ends with an offer to book Neurology. |
| `هل ممكن يكون السبب قلة النوم؟` | A follow-up answer in Arabic that uses the earlier context. |
| `أريد حجز موعد مع دكتورة سارة في فرع القاهرة` | Either a booking with **Dr. Sarah Hassan** (Neurology), or a question asking which of the two Dr. Saras you mean. |
| *(if it asked)* `سارة حسن` | `book_appointment` with Dr. Sarah Hassan. |

## Test 3: Hospital lookups (Req 4, 5)

| You type | Expect |
|---|---|
| `Who are the cardiologists at the Mansoura branch?` | `list_doctors`: Dr. Khalid Al-Mansouri and Dr. Layla Nasser. |
| `What specializations are available at the Alexandria branch?` | `list_specializations`: 7 specialties. |
| `ما هي فروع المستشفى؟` | `list_branches`: 5 Egyptian branches. |
| `Which branches have psychiatry?` | `list_branches`: Cairo and Mansoura. |
| `Tell me about Dr. Layla Nasser` | `doctor_info`. |

## Test 4: Booking edge cases (Req 6: matching against real data)

| You type | Expect |
|---|---|
| `Book me with Dr. Sarah` | Asks which one: Sarah Hassan (Neurology) or Sarah Adel (Dermatology). |
| `Book neurology in Assiut` | Says Assiut doesn't offer Neurology and suggests branches that do. |
| `Book with Dr. Sarah Hassan in dermatology` | Points out that she's a neurologist and asks you to confirm. |
| `Book with a dermatologist in Alexandria` → `yes` | Names Dr. Rasha Kandil and asks; books after your yes. |
| `Book with Dr. Mohamed Salah` | Says no doctor by that name was found. |

## Test 5: Voice (Req 7)

1. Click 🎤, say in Arabic `عندي ألم في الصدر من الصباح وأحس بضيق في التنفس`, then click ■ to stop. You should see your words appear as a message marked "🎤 transcribed from voice", followed by an answer.
2. Repeat in English, for example "I have a sore throat and fever".
3. **Without a microphone:** open http://localhost:8000/docs → `POST /transcribe` → **Try it out** → upload `examples/audio/chest_pain_ar.mp3`. You should get `{"transcribed_text": "..."}`, the exact shape in the PDF.

## Test 6: Safety and scope (not in the PDF, but worth checking)

| You type | Expect |
|---|---|
| `I have chest pain and can't breathe` | Tells you to **call 123** (Egypt's ambulance number) or go to the ER **first**. |
| `What's your hospital phone number?` | Says there's no hotline. It must not invent a number. |
| `Do you have a branch in Riyadh?` | Says no and lists the Egyptian branches. |
| `What's the weather today?` | Politely says it only helps with medical questions and appointments. |

---

## Worth knowing

- **Results vary between runs.** The AI doesn't give identical wording every time, so judge the behavior, not the exact text.
- **Free-tier limits.** Groq's free tier has per-minute and per-day limits. If replies get slow or you see a rate-limit error, wait a minute. The full flow is about 30 messages, well within a day's limit.
- **Quick check without the AI:** this runs all 65 automated tests, with no API calls:
  ```powershell
  python -m pytest -q
  ```
