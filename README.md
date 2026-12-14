# Arabic Medical Assistant

An Arabic/English AI medical assistant for a hospital group, demonstrated with a fictional group, **Wafa Health Group**, and generated test data.

> Built as a technical assessment for an AI engineering role.

It:

- takes symptoms in natural language, by text or voice;
- gives empathetic recommendations grounded in the hospital's own medical knowledge base;
- always offers to book with the right specialty;
- answers action requests (book, find doctors, list specializations or branches) with **verified, structured JSON** built from the hospital's real data.

```
FastAPI · Groq free tier (gpt-oss-120b, whisper-large-v3) · local multilingual embeddings (fastembed) · hybrid NumPy index · RapidFuzz · vanilla JS UI
```

**It runs entirely on free services.** The LLM calls use the OpenAI-compatible API format, so the same code also runs on OpenAI, Google Gemini or a local Ollama server by changing two lines in `.env`.

---

## 1. Quick start

**Requirements:** Python 3.10+ and a free Groq API key from https://console.groq.com/keys (no credit card needed).

```bash
pip install -r requirements.txt
cp .env.example .env              # then set GROQ_API_KEY=gsk_...
uvicorn app.main:app --reload
```

On first start, the local embedding model (~120 MB) is downloaded once into `.cache/models/`.

- Chat UI (text and microphone): http://localhost:8000/
- Interactive API docs (Swagger): http://localhost:8000/docs

**With Docker:**

```bash
docker build -t wafa-chatbot .
docker run -p 8000:8000 --env-file .env wafa-chatbot
```

**Tests** (offline, no API key needed; they use a scripted fake LLM and a fake embedder):

```bash
python -m pytest -q
```

**Regenerate the example conversations** against the real model:

```bash
python scripts/run_examples.py
```

This writes `examples/EXAMPLES.md` and `examples/conversations.json`. It also creates the Arabic voice sample with free gTTS. To use your own recording instead, pass `--audio my_voice.m4a`.

**Configuration** (`.env`):

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (none) | Required for `/chat` and `/transcribe`. The data endpoints and UI work without it. |
| `LLM_BASE_URL` | Groq's endpoint | Any OpenAI-compatible API. Empty = OpenAI (then use `OPENAI_API_KEY`). Each key is only ever sent to its own provider. |
| `CHAT_MODEL` | `openai/gpt-oss-120b` | Conversation, routing and tool calling |
| `TRANSCRIBE_MODEL` | `whisper-large-v3` | Speech-to-text |
| `EMBEDDING_PROVIDER` | `local` | `local` = free model on this machine; `api` = the provider's embeddings endpoint |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Knowledge-base retrieval |
| `STRUCTURED_OUTPUT` | `auto` | `auto`: strict JSON schema on OpenAI, JSON requested by the prompt on Groq (which rejects a schema together with tools). `on` / `off` to force. |
| `RAG_TOP_K` | `3` | Knowledge-base entries given to the model per message |
| `MAX_HISTORY_MESSAGES` | `30` | Conversation memory per session |

`.env.example` has ready-made blocks for Groq, OpenAI and local Ollama.

---

## 2. Approach and system design

```
              ┌──────────── Browser UI / any client ────────────┐
              │  text ─────────────┐         audio ──┐          │
              └────────────────────┼─────────────────┼──────────┘
                                   │                 ▼
                                   │        POST /transcribe ──► Whisper ──► {"transcribed_text"}
                                   ▼                 │ (text is sent to /chat like any message)
                           POST /chat {message, session_id}
                                   │
         ┌─────────────────────────┼──────────────────────────────────────────┐
         │ ChatEngine              ▼                                          │
         │  1. session history  (multi-turn memory, per session_id)           │
         │  2. RAG: embed last user turns ─► cosine search over medical KB    │
         │  3. LLM call: system prompt (hospital identity + rules)            │
         │              + history + retrieved KB context + user message       │
         │              + 5 tool definitions + JSON schema for text answers   │
         │                        │                                           │
         │        ┌───────────────┴────────────────┐                          │
         │   text answer                      tool call                       │
         │        │                     HospitalTools (pure Python)           │
         │        │                     fuzzy-match against hospital.json     │
         │        │                   ┌────────────┴─────────────┐            │
         │        │               resolved                  ambiguous/missing │
         │        │                   │                 feedback ─► LLM asks  │
         │        ▼                   ▼                 one clarifying question│
         │ {"type":"answer",…}  {"type":"action",…}                           │
         └────────────────────────────────────────────────────────────────────┘
```

### How each requirement is met

| Requirement | Implementation |
|---|---|
| **1. Context-aware conversation, Arabic + English** | `SessionStore` (`app/chat.py`) keeps each session's history, including tool calls and their results, and sends it on every turn. The system prompt requires replying in the language of the latest message. Retrieval also uses the previous user turn, so short follow-ups ("could it be lack of sleep?") still find the right content. |
| **2. Symptom assessment** | The system prompt sets the answer structure (empathy → possible causes → self-care → when to see a doctor), adds safety rules and red-flag escalation, and requires every medical answer to end with a booking offer. The JSON schema also returns `suggested_specialty`, which is then checked against real data. |
| **3. Knowledge-base grounding (RAG)** | `data/medical_kb.json` holds 35 conditions, each with symptoms, self-care, when to see a doctor, emergency signs, Arabic keywords and the specialty that treats it. Entries are embedded once with a local multilingual model (cached in `data/kb_index.npz`). Search is **hybrid**: semantic similarity plus a keyword-overlap boost against the Arabic keywords, so short dialect questions ("حرقان في البول") still find the right entry. Each message retrieves the top-k entries, which go into the prompt. The response includes `sources` showing which entries were used. |
| **4. Medical question vs action request** | OpenAI **tool calling**. Medical questions get a text answer; action requests make the model call a tool. **The backend, not the model, decides the response shape.** If a tool resolves, its JSON is returned as-is and any text the model wrote is dropped, so a response is never a mix of both. |
| **5. Hospital data lookup** | Tools: `list_doctors`, `doctor_info`, `list_specializations`, `list_branches`. The same data is also available through plain REST endpoints (`/hospital/*`). |
| **6. Booking flow** | `book_appointment` takes whatever the model extracted from the whole conversation (doctor, specialty, branch, preferred day). `HospitalTools` then checks it against the data: it normalizes Arabic letters, strips titles like "Dr."/"د.", fuzzy-matches names, and checks that the specialty is offered at the branch. It returns verified IDs (`doctor_id`, `specialty_id`, `branch_id`, `hospital_id`). Ambiguous input ("Dr. Sarah" matches two doctors), missing input or wrong details come back to the model as structured feedback, and the model asks one clarifying question. **The system never picks a doctor for the user:** if only a specialty and branch are known, it lists the available doctors and asks which one, or asks the user to confirm when there is only one. |
| **7. Voice input (optional, implemented)** | `POST /transcribe` returns `{"transcribed_text": ...}` using Whisper with automatic Arabic/English detection. The UI records from the microphone, transcribes, then sends the text to `/chat`. `POST /chat/voice` does both steps in one call. |

### Design decisions

- **The LLM extracts, the code verifies.** The model never writes booking JSON itself. It only fills loose tool arguments like `{"doctor_name": "Dr. Sarah", "branch": "القاهرة"}`, and deterministic code turns them into verified records. This prevents made-up doctors and IDs, and the matching logic can be unit-tested.
- **Retrieval runs on every turn, not as a tool.** The requirement is that answers are grounded, so retrieval shouldn't depend on the model deciding to search. Retrieved context is added to the current request only and not stored in history, which keeps history small.
- **Provider-tolerant requests.** Providers differ in what they accept alongside tools (for example, a JSON schema). If the provider rejects an optional feature, the engine drops it, remembers that, and falls back to JSON requested by the prompt, which the parser reads even inside code fences.
- **A NumPy index instead of a vector database.** With dozens of entries, a normalized matrix and a dot product is instant and needs no setup. `KnowledgeBase` keeps a small interface (`build`, `search`), so swapping in Chroma or pgvector later is a local change.
- **In-memory sessions.** Enough for a demo. In production, `SessionStore` would move to Redis with a TTL.

---

## 3. AI models and why

All three are **free**. The chat and speech models run on Groq's free tier; the embedding model runs locally.

| Model | Used for | Why |
|---|---|---|
| **gpt-oss-120b** on Groq (configurable) | Conversation, intent routing, tool arguments, answers | Open-weight model with reliable function calling, good Arabic and English, and very fast responses on Groq at no cost. Alternatives with one `.env` change: `llama-3.3-70b-versatile` on Groq, or `gpt-4.1-mini` on OpenAI. |
| **paraphrase-multilingual-MiniLM-L12-v2** (local) | Knowledge-base retrieval | Free, runs on the CPU via ONNX (no GPU, no API calls), supports 50+ languages including Arabic, so an Arabic question finds an English-written entry. Combined with keyword matching on the entries' Arabic keywords. |
| **whisper-large-v3** on Groq (configurable) | Speech-to-text | The most accurate open Whisper model for Arabic, including dialects, with automatic language detection, so the same endpoint handles Arabic and English. Free on Groq. A domain prompt helps with medical words. |

---

## 4. Prompt design strategy

The prompts are in `app/prompts.py`. The system prompt is built from the hospital data at startup, so the bot always knows its real branches and specialties.

1. **Identity.** The bot is "Wafa Assistant", speaking for Wafa Health Group ("our doctors", "our branches"). The prompt includes a compact overview of all 5 branches, the specializations each offers, and Egypt's public ambulance number (123), with an explicit rule never to invent any other phone number. Doctors are *not* in the prompt; they're only reachable through tools, which keeps the prompt small and forces verified lookups.
2. **Language rule.** Reply in the language of the *latest* message: clear MSA that Egyptian and Gulf speakers can follow, with English terms in brackets where useful.
3. **Explicit two-way routing.** The prompt defines both message types with examples, including that "yes" / "نعم" / "أيوه" after a booking offer is a booking request. It says never to answer hospital-data questions from memory, and to fill tool arguments from the whole conversation (for example, the specialty recommended two turns earlier).
4. **Grounding.** Retrieved entries are sent as a separate system message labeled as the hospital's medical library, with instructions to prefer it over general knowledge and ignore it for action requests. Each entry names the specialty that treats the condition, so the booking suggestion points at the right department.
5. **Answer structure and safety.** 3–6 sentences: empathy → possible causes (never a definitive diagnosis) → self-care → when to see a doctor. Over-the-counter medicines only, "as directed on the label". **Red flags** (chest pain with breathlessness, stroke signs, meningitis signs, self-harm) must *open* the answer with "call an ambulance on 123 or go to the nearest emergency department". 123 is Egypt's real national ambulance number; the fictional hospital deliberately has no hotline, so the model has no invented number to repeat.
6. **Always offer to book.** Every medical answer ends with a natural booking offer for the specific specialty, and `suggested_specialty` is returned in the JSON so a UI can show a "Book" button.
7. **Clarification.** When a tool reports something missing or ambiguous, the tool result includes an `instruction` field telling the model what to ask, and the model asks *one* short question.
8. **Structured output.** Text answers use a strict JSON schema (`answer`, `suggested_specialty`). Tool schemas have clear descriptions with examples in both languages.

---

## 5. API

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | `{"message": "...", "session_id": "optional"}` → an answer or an action, plus `session_id` |
| `DELETE` | `/chat/{session_id}` | Clear a conversation |
| `POST` | `/transcribe` | Multipart `file` (mp3/wav/m4a/webm/ogg, up to 25 MB) → `{"transcribed_text": "..."}` |
| `POST` | `/chat/voice` | Transcribe and chat in one call → `{"transcribed_text", "response"}` |
| `GET` | `/hospital`, `/hospital/branches`, `/hospital/specializations`, `/hospital/doctors` | Direct data lookups, with optional `branch` / `specialization` query parameters |
| `GET` | `/health` | Status and whether the API key is configured |

### Response shapes

Every chat response has `"type": "answer"` or `"type": "action"`, never both.

```jsonc
// Medical question
{ "session_id": "…", "type": "answer",
  "answer": "الصداع الشديد المصحوب بالحمى… هل تودّ أن أحجز لك موعداً مع أحد أطباء الباطنة لدينا؟",
  "suggested_specialty": "Internal Medicine", "suggested_specialty_id": "SPC-01",
  "sources": [{ "id": "KB-003", "title": "Headache with fever" }] }

// Booking: verified against hospital data
{ "session_id": "…", "type": "action", "action": "book_appointment",
  "doctor_id": "DOC-004", "doctor_name": "Dr. Sarah Hassan", "doctor_name_ar": "د. سارة حسن",
  "specialty_id": "SPC-03", "specialty": "Neurology",
  "branch_id": "BR-01", "branch": "Cairo",
  "hospital_id": "HG-01", "hospital": "Wafa Health Group - Cairo Branch",
  "branch_address": "Abbas El Akkad St, Nasr City, Cairo",
  "available_days": ["Sunday", "Tuesday", "Thursday"] }

// Listing doctors
{ "type": "action", "action": "list_doctors", "specialty": "Cardiology", "branch": "Mansoura", "count": 2,
  "doctors": [ { "id": "DOC-033", "name": "Dr. Khalid Al-Mansouri", "specialty": "Cardiology", … },
               { "id": "DOC-034", "name": "Dr. Layla Nasser", "specialty": "Cardiology", … } ] }

// Listing specializations
{ "type": "action", "action": "list_specializations", "branch": "Alexandria", "branch_id": "BR-03",
  "specializations": ["Internal Medicine", "Cardiology", "Neurology", "Orthopedics", "Dermatology", "ENT", "Urology"],
  "specializations_detail": [ … ] }

// Voice
{ "transcribed_text": "عندي ألم في الصدر من الصباح وأحس بضيق في التنفس" }
```

Action identifiers: `book_appointment`, `list_doctors`, `doctor_info`, `list_specializations`, `list_branches`.

---

## 6. The generated test dataset

All of it is fictional and was generated with AI for this task.

**`data/hospital.json`**, produced by `scripts/generate_hospital_data.py` (deterministic):

- **Group:** Wafa Health Group (مجموعة وفاء الصحية), `HG-01`, Egypt only
- **5 branches, all in Egypt:** Cairo (Nasr City), Giza (Sheikh Zayed), Alexandria (Smouha), Mansoura, Assiut, each with an address and the specializations it offers
- **No phone numbers.** Invented numbers could belong to real people or businesses, so the dataset has none. The only number the bot gives is Egypt's public ambulance number, 123.
- **14 specializations** with English and Arabic names, from Internal Medicine to Psychiatry
- **51 doctors** with English and Arabic names, title, years of experience and available days. The generator checks that every specialization a branch offers has at least one doctor there.
- Includes the doctors from the task's examples (Dr. Sarah Hassan in Neurology in Cairo; Dr. Khalid Al-Mansouri and Dr. Layla Nasser in Cardiology, moved to the Mansoura branch). A second "Dr. Sarah" (Sarah Adel, Dermatology) is there on purpose to show how ambiguous names are clarified.

**`data/medical_kb.json`**, the hospital's medical library: 35 common conditions (headaches, fever, chest pain, reflux, UTI, eczema, asthma, anxiety, and more). Each entry has symptoms, self-care advice, when to see a doctor, emergency red flags, Arabic keywords, and the specialty at our hospital that treats it.

---

## 7. Example conversations

See **[`examples/EXAMPLES.md`](examples/EXAMPLES.md)**, generated by `scripts/run_examples.py` against the real model:

1. A multi-turn medical conversation in English: symptoms → follow-up → booking at a branch → the bot asks the user to confirm the doctor → booking
2. The same in Arabic, using Egyptian dialect, ending in a booking with "Dr. Sarah"
3. Asking about cardiologists in Mansoura, specializations in Alexandria, and branches, plus clarifying an ambiguous "Dr. Sarah"
4. Voice: an Arabic audio file → `/transcribe` → processed as a chat message

---

## 8. Project structure

```
app/
  main.py         FastAPI routes (chat, voice, hospital data, UI)
  chat.py         ChatEngine: sessions, RAG injection, LLM call, tool routing
  tools.py        Tool schemas + HospitalTools (verification, structured actions)
  hospital.py     Data access, Arabic/English fuzzy matching
  rag.py          Knowledge-base embedding, cached index, search
  prompts.py      System prompt, context template, answer JSON schema
  text_utils.py   Arabic normalization, title stripping, language detection
  config.py       Settings from environment
data/             hospital.json, medical_kb.json (+ kb_index.npz cache, generated)
.cache/models/    local embedding model (downloaded on first run, not committed)
frontend/         index.html: chat UI with microphone recording
scripts/          generate_hospital_data.py, build_index.py, run_examples.py
tests/            58 offline tests (matching, tools, RAG, chat routing, API)
examples/         Generated example conversations and voice sample
```

---

## 9. Limitations and next steps

- **Not a medical device.** The bot gives general guidance only and always points users to a doctor or to emergency services.
- Sessions are in memory. Use Redis in production.
- Free tiers have rate limits (requests per minute and per day). That's plenty for a demo; a production deployment would use a paid plan.
- Booking returns the data a booking system needs. It doesn't reserve a time slot, because no scheduling system was in scope.
- Possible extensions: streaming responses, real appointment-slot availability, an admin UI for the knowledge base, and an evaluation set to measure routing accuracy and Arabic answer quality.
