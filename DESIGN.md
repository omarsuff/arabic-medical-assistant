# Design notes

Details behind the [README](README.md): architecture, how each requirement is met, the API and configuration.

## Architecture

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

## How each requirement is met

| Requirement | Implementation |
|---|---|
| **1. Context-aware conversation, Arabic + English** | `SessionStore` (`app/chat.py`) keeps each session's history, including tool calls and their results, and sends it on every turn. The system prompt requires replying in the language of the latest message. A message with new symptoms is searched on its own; a short follow-up ("could it be lack of sleep?") that matches nothing well alone is searched together with the previous user message, so it still finds the right content. |
| **2. Symptom assessment** | The system prompt sets the answer structure (empathy → possible causes → self-care → when to see a doctor), adds safety rules and red-flag escalation, and requires every medical answer to end with a booking offer. The JSON schema also returns `suggested_specialty`, which is then checked against real data. |
| **3. Knowledge-base grounding (RAG)** | `data/medical_kb.json` holds 35 conditions, each with symptoms, self-care, when to see a doctor, emergency signs, Arabic keywords and the specialty that treats it. Entries are embedded once with a local multilingual model (cached in `data/kb_index.npz`). Search is **hybrid**: semantic similarity plus a keyword-overlap boost against the Arabic keywords, so short dialect questions ("حرقان في البول") still find the right entry. Each message retrieves the top-k entries, which go into the prompt. The response lists as `sources` only the entries that clearly match: close to the best score and sharing a specific symptom word with the message (so "Ear pain" is not shown for chest pain). |
| **4. Medical question vs action request** | OpenAI **tool calling**. Medical questions get a text answer; action requests make the model call a tool. **The backend, not the model, decides the response shape.** If a tool resolves, its JSON is returned as-is and any text the model wrote is dropped, so a response is never a mix of both. |
| **5. Hospital data lookup** | Tools: `list_doctors`, `doctor_info`, `list_specializations`, `list_branches` (which also checks a city, so "a branch in Riyadh?" gets a clear "no"). The same data is also available through plain REST endpoints (`/hospital/*`). |
| **6. Booking flow** | `book_appointment` takes whatever the model extracted from the whole conversation (doctor, specialty, branch, preferred day). `HospitalTools` then checks it against the data: it normalizes Arabic letters, strips titles like "Dr."/"د.", fuzzy-matches names, and checks that the specialty is offered at the branch. It returns verified IDs (`doctor_id`, `specialty_id`, `branch_id`, `hospital_id`). Ambiguous input ("Dr. Sarah" matches two doctors), missing input or wrong details come back to the model as structured feedback, and the model asks one clarifying question. **The system never picks a doctor for the user:** if only a specialty and branch are known, it lists the available doctors and asks which one, or asks the user to confirm when there is only one. |
| **7. Voice input (optional, implemented)** | `POST /transcribe` returns `{"transcribed_text": ...}` using Whisper with automatic Arabic/English detection. The UI records from the microphone, transcribes, then sends the text to `/chat`. `POST /chat/voice` does both steps in one call. |

## Design decisions

- **The LLM extracts, the code verifies.** The model never writes booking JSON itself. It only fills loose tool arguments like `{"doctor_name": "Dr. Sarah", "branch": "القاهرة"}`, and deterministic code turns them into verified records. This prevents made-up doctors and IDs, and the matching logic can be unit-tested.
- **Retrieval runs on every turn, not as a tool.** The requirement is that answers are grounded, so retrieval shouldn't depend on the model deciding to search. Retrieved context is added to the current request only and not stored in history, which keeps history small.
- **Provider-tolerant requests.** Providers differ in what they accept alongside tools (for example, a JSON schema). If the provider rejects an optional feature, the engine drops it, remembers that, and falls back to JSON requested by the prompt, which the parser reads even inside code fences.
- **A NumPy index instead of a vector database.** With dozens of entries, a normalized matrix and a dot product is instant and needs no setup. `KnowledgeBase` keeps a small interface (`build`, `search`), so swapping in Chroma or pgvector later is a local change.
- **In-memory sessions.** Enough for a demo. In production, `SessionStore` would move to Redis with a TTL.

## API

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

## Configuration

All settings come from `.env`:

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

## Project structure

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
tests/            65 offline tests (matching, tools, RAG, chat routing, API)
examples/         Generated example conversations and voice sample
```

## Limitations and next steps

- **Not a medical device.** The bot gives general guidance only and always points users to a doctor or to emergency services.
- Sessions are in memory. Use Redis in production.
- Free tiers have rate limits (requests per minute and per day). That's plenty for a demo; a production deployment would use a paid plan.
- Booking returns the data a booking system needs. It doesn't reserve a time slot, because no scheduling system was in scope.
- Possible extensions: streaming responses, real appointment-slot availability, an admin UI for the knowledge base, and an evaluation set to measure routing accuracy and Arabic answer quality.
