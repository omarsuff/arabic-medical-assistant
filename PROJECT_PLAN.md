# AI Medical Chatbot: Project Plan

This plan covers the "AI-Powered Medical Chatbot" task: whether it can be built, how long it will take, what I need from you, and what we'll hand in.

---

## 1. Can we build it?

**Yes.** Nothing here is unusual. It's a standard modern setup: an LLM with tool calling, retrieval from our own data (RAG), structured JSON output, and speech-to-text. Every requirement maps to a known building block:

| # | Requirement | How we solve it |
|---|---|---|
| 1 | Context-aware conversation, Arabic + English | Keep each conversation's message history in a session (keyed by `session_id`) and send it to the LLM on every turn. Modern LLMs handle Arabic and English well, and the system prompt tells the model to reply in the user's language. |
| 2 | Symptom assessment + suggest booking | The system prompt sets the persona (an assistant for our hospital group), a safe and empathetic tone, an emergency warning for red-flag symptoms, and a rule to end every medical answer with an offer to book. |
| 3 | Grounded in the hospital's medical dataset | **RAG:** we write a medical knowledge base (conditions, symptoms, advice, which specialty treats what), split it into chunks, and embed it with a **multilingual** embedding model so Arabic questions find English content and vice versa. The top matches go into the prompt as context. |
| 4 | Medical question vs action request | **LLM tool calling (function calling).** The model either answers in text (medical) or calls a tool such as `book_appointment`, `list_doctors`, `list_specializations` or `list_branches`. The backend runs the tool against the real data and returns **pure structured JSON**, so a response is never a mix of both. |
| 5 | Hospital data lookup | A JSON or SQLite dataset of branches, specializations and doctors, plus lookup functions the tools call. |
| 6 | Booking flow | The `book_appointment` tool takes doctor, specialty and branch from the conversation, then **fuzzy-matches** them against the real data (handling "Dr. Sarah", Arabic spellings and typos) and returns verified IDs. If the match is ambiguous or something is missing, it asks a clarifying question. |
| 7 | Voice input (optional) | A `/transcribe` endpoint that accepts an audio file, transcribes it with **Whisper** (supports Arabic and English), and returns `{ "transcribed_text": ... }`. The frontend then sends that text to `/chat`. |

---

## 2. Proposed tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend | **Python + FastAPI** | Quick to build, auto-generated Swagger docs (`/docs`) that reviewers can try directly, and the best AI library support. |
| LLM | **Claude (Anthropic)** or **GPT (OpenAI)**: your pick | Both have strong Arabic, reliable tool calling and structured output. The code will keep the provider swappable. |
| Embeddings | Multilingual model (e.g. `multilingual-e5` via sentence-transformers, runs locally and free, or the OpenAI embeddings API) | Retrieval has to work across Arabic and English. |
| Vector store | NumPy index cached on disk (built) | Simpler than ChromaDB for ~35 entries: instant search, no extra dependency. |
| Speech-to-text | **Whisper**: OpenAI API or local `faster-whisper` | Best open option for Arabic. Local means free but slower. |
| Hospital data | JSON files that we generate (see section 5) | The task explicitly allows AI-generated test data. |
| Frontend (bonus) | A simple chat page (HTML/JS or Streamlit) with a mic button | Not required, but it makes the demo much stronger. |

### Request flow

```
User (text or audio)
   │
   ├── audio ─► /transcribe ─► Whisper ─► text
   │
   ▼
/chat (session_id, message)
   │
   ├─► load conversation history
   ├─► RAG: embed message ─► search medical KB ─► top-k chunks
   ├─► LLM (system prompt + history + retrieved context + tool definitions)
   │       │
   │       ├── text answer           ─► { "answer": "..." }
   │       └── tool call             ─► run lookup / fuzzy match on hospital data
   │                                 ─► { "action": "book_appointment", ... }
   ▼
JSON response
```

---

## 3. How long will it take?

| Phase | Work | Estimate |
|---|---|---|
| 1 | Project setup, generate hospital dataset + medical knowledge base | 0.5 day |
| 2 | RAG pipeline (chunk, embed, retrieve) | 0.5 day |
| 3 | Chat endpoint, sessions, system prompt, tool calling, action JSON responses | 1 day |
| 4 | Booking flow with fuzzy matching, Arabic name handling, clarifying questions | 0.5 day |
| 5 | Voice transcription endpoint | 0.25 day |
| 6 | Simple frontend (optional) | 0.5 day |
| 7 | Testing in both languages, example conversations, README | 0.5–1 day |
| | **Total** | **About 3–4 working days** for a polished submission. **1.5–2 days** for a minimal one (no frontend, light testing). |

I write the code fast. Most of the real time goes into **your** side: installing things, running and testing, reviewing the Arabic answers, and recording examples. If you're available to test as I build, we can probably finish the core in **1–2 sessions**.

---

## 4. What I need from you

### Must have
1. **An LLM provider and API key.** Anthropic (Claude) or OpenAI. Put the key in a `.env` file yourself; don't paste it in chat. Expected cost for building and testing: **a few dollars at most.**
   - If you want voice through the API, an **OpenAI key** covers Whisper too. Otherwise I'll use local Whisper (free, ~1–2 GB download, slower on CPU).
2. **Python 3.10+** installed. You have Python 3.12, which is fine.
3. **Where the project should live.** A folder path, and a GitHub repo if you're submitting through one.
4. **The deadline.** It decides whether we build the full version or the minimal one.

### Decisions (I'll use the default if you don't care)
| Question | Default |
|---|---|
| Frontend or API only? | Simple web chat page with a mic button |
| Hospital group name and countries | Invent one (e.g. Egypt + KSA branches, 4–5 branches, ~10 specialties, ~40 doctors) |
| Medical dataset: write it with AI, or use a public one (e.g. MedQuAD)? | AI-written, around 40–60 common conditions in Arabic and English, each mapped to a specialty, so retrieval can also recommend the right department |
| Docker? | Yes, include a `Dockerfile` for one-command run (plus normal `pip install`) |
| Deploy online? | No, local only, unless you want a live demo link |

### Nice to have
- Any **company template or rules** for the submission (repo structure, language, README format).
- Being available to **test in Arabic** and flag anything that sounds unnatural.

---

## 5. Deliverables (what we'll submit)

| Deliverable required by the task | What we'll provide |
|---|---|
| **Full source code** | A clean repo: `app/` (FastAPI, LLM client, RAG, tools, transcription), `data/`, `frontend/`, `tests/`, `requirements.txt`, `.env.example`, `Dockerfile` |
| **README: approach and system design** | Architecture diagram (like the one above), how intent routing works through tool calling, how RAG grounding works, how booking matching works |
| **README: AI model(s) used and why** | LLM choice (Arabic quality, tool-calling reliability, cost), embedding model (multilingual retrieval), Whisper (Arabic speech-to-text accuracy) |
| **README: prompt design strategy** | Persona and hospital identity, same-language rule, safety (no diagnosis claims, emergency red flags → call emergency services), always offering to book, how retrieved context is inserted, tool descriptions, strict "text or action, never both" rule |
| **README: configure and run** | `.env` setup, `pip install -r requirements.txt`, `uvicorn` command, Docker command, ingesting the knowledge base, opening `/docs` or the frontend |
| **Generated hospital test dataset** | `data/hospital.json` (group, branches, specializations per branch, doctors with IDs) and `data/medical_kb/` (the medical knowledge base) |
| **Example conversation: multi-turn medical → booking suggestion** | `examples/` with real request/response JSON (Arabic and English): symptoms → follow-up question → recommendation + booking offer → user says yes → `book_appointment` JSON |
| **Example: asking about doctors or specializations** | `list_doctors`, `list_specializations` and `list_branches` responses |
| **Example: voice input** | A sample Arabic audio file, its `/transcribe` response, and the chat reply that follows |

### Extras (if time allows, they help us stand out)
- A few automated tests (intent routing, fuzzy matching, language detection).
- Emergency red-flag detection (e.g. chest pain + shortness of breath → urgent-care message first).
- The ability to switch LLM providers through config.

---

## 6. Response formats we'll use

```json
// Medical question
{ "type": "answer", "answer": "...", "suggested_specialty": "Neurology" }

// Booking
{ "type": "action", "action": "book_appointment",
  "doctor_id": "DOC-014", "doctor_name": "Dr. Sarah Hassan",
  "specialty_id": "SPC-03", "specialty": "Neurology",
  "branch_id": "BR-01", "branch": "Cairo",
  "hospital_id": "HG-01", "hospital": "Al Raya Medical Group - Cairo Branch" }

// List doctors / specializations / branches
{ "type": "action", "action": "list_doctors", "branch": "Riyadh", "specialty": "Cardiology", "doctors": [ ... ] }

// Voice
{ "transcribed_text": "..." }
```

The task asks for hospital **identifiers**, so the booking JSON includes IDs, not only names. A `type` field lets the frontend tell the two response types apart easily.

---

## 7. Risks and how we handle them

| Risk | Mitigation |
|---|---|
| LLM mixes text with an action | The backend decides the shape: if a tool was called, return only the tool's JSON. |
| User gives a partial or misspelled doctor name, or writes it in Arabic | Fuzzy matching plus Arabic and English name fields. Ambiguous → clarifying question. Not found → suggest available doctors. |
| Answers drift into generic medical knowledge | The prompt tells the model to rely on the retrieved context; the README explains it. |
| Medical safety | A disclaimer, no definitive diagnoses, and an emergency escalation rule. |
| Arabic dialects (Egyptian, Gulf) | Both the LLM and Whisper handle them reasonably; we'll test a few. |

---

**Next step:** send me the provider you chose (Claude or OpenAI), the project folder, and the deadline, and I'll start building.
