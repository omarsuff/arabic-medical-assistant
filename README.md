# Arabic Medical Assistant

An Arabic/English AI medical assistant for a hospital group, demonstrated with a fictional group, **Wafa Health Group**, and generated test data.

> Built as a technical assessment for an AI engineering role.

Patients describe symptoms by text or voice. The assistant answers with empathetic advice grounded in the hospital's own medical knowledge base, then offers to book with the right specialty. Requests to book or to look up doctors, branches and specializations return **verified, structured JSON**.

More detail: [DESIGN.md](DESIGN.md) (architecture, API, configuration) · [TESTING.md](TESTING.md) (manual test flow) · [examples/EXAMPLES.md](examples/EXAMPLES.md) (real conversations).

## How to run

Requires Python 3.10+ and a free Groq API key from https://console.groq.com/keys (no credit card).

```bash
pip install -r requirements.txt
cp .env.example .env              # then set GROQ_API_KEY=gsk_...
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the chat page (text and microphone), or http://localhost:8000/docs for the API. On first start, a small local embedding model (~120 MB) is downloaded once.

- **Tests** (offline, no key needed): `python -m pytest -q`
- **Regenerate the example conversations:** `python scripts/run_examples.py`
- **Docker:** `docker build -t medical-assistant .` then `docker run -p 8000:8000 --env-file .env medical-assistant`
- **Other providers:** the code uses the OpenAI-compatible API, so OpenAI, Gemini or a local Ollama server work by changing two lines in `.env` (see `.env.example`).

## Approach and system design

Each message to `POST /chat` goes through one engine (`app/chat.py`):

1. **Memory:** the session's history is loaded, so follow-up questions keep their context.
2. **Retrieval (RAG):** the message is matched against the medical knowledge base, using a multilingual embedding model plus Arabic keyword matching. A message that describes new symptoms is searched on its own; a short follow-up ("what if it gets worse?") is searched together with the previous message. The best entries go into the prompt. The answer lists only the sources that clearly match: close to the best score and sharing a specific symptom word with the message.
3. **LLM with tools:** the model either answers a medical question in text, or calls a tool for an action (book, list doctors, list specializations, list branches, doctor info).
4. **Verification:** tool calls are resolved by plain Python against `data/hospital.json`. It fuzzy-matches Arabic and English names, checks that the specialty exists at the branch, and says so plainly when a city has no branch ("Do you have a branch in Riyadh?"). If something is ambiguous ("Dr. Sarah" matches two doctors) or missing, the model asks one clarifying question. It never picks a doctor for the user.

The backend, not the model, decides the response shape: `{"type": "answer", ...}` or `{"type": "action", ...}`, never both. Voice goes through `POST /transcribe` (Whisper), and the text is then sent as a normal chat message.

**Safeguards for model mistakes.** Free models sometimes misbehave, so the backend checks rather than trusts:

- If a lookup question ("which branches have psychiatry?") is answered in text, the model is asked again for a tool call. If it still refuses, the lookup is chosen from the question's wording. Filters the user named but the model left out are filled in from the message.
- Invalid tool calls and empty replies are retried. If the provider still rejects the output, the user gets a "please rephrase" reply instead of an error.
- If a medical answer doesn't end with a booking offer, one is added in the user's language.

## AI models and why

All free: the chat and speech models run on Groq's free tier, and the embedding model runs locally.

| Model | Used for | Why |
|---|---|---|
| `gpt-oss-120b` (Groq) | Conversation, routing, tool calls | Reliable tool calling, good Arabic and English, fast, free. `gpt-oss-20b` also works, with weaker Arabic; set `CHAT_MODEL` in `.env` |
| `paraphrase-multilingual-MiniLM-L12-v2` (local) | Knowledge-base search | Arabic questions find English-written entries; runs on CPU with no API calls |
| `whisper-large-v3` (Groq) | Speech-to-text | Most accurate open model for Arabic, including dialects; detects the language automatically |

## Prompt design strategy

The system prompt (`app/prompts.py`) is built from the hospital data at startup.

- **Identity:** it speaks for Wafa Health Group and knows its branches and specializations. Doctors are only reachable through tools, so they can't be invented.
- **Language:** it replies in the language of the user's latest message; the code also states that language explicitly on every turn.
- **Routing:** it defines medical questions versus action requests, with examples such as "yes" / "نعم" after a booking offer meaning "book".
- **Grounding:** retrieved entries are given as the hospital's medical library, to be preferred over general knowledge.
- **Answers:** empathy, possible causes (never a diagnosis), self-care, when to see a doctor, and always ending with an offer to book. Red flags must start with "call an ambulance on 123", Egypt's real national number, before anything else. The fictional hospital has no phone numbers, so none can be invented.

## Test dataset

All fictional, generated for this task (`scripts/generate_hospital_data.py`):

- **`data/hospital.json`:** 5 branches in Egypt (Cairo, Giza, Alexandria, Mansoura, Assiut), 14 specializations and 51 doctors, with English and Arabic names. It includes the task's sample doctors: Dr. Sarah Hassan in Neurology in Cairo, and Dr. Khalid Al-Mansouri and Dr. Layla Nasser in Cardiology, at Mansoura instead of the sample's Riyadh.
- **`data/medical_kb.json`:** 35 common conditions, each with symptoms, self-care, when to see a doctor, emergency signs, Arabic keywords and the specialty that treats it.

## Example conversations

[examples/EXAMPLES.md](examples/EXAMPLES.md) has real transcripts (generated with `gpt-oss-20b`, because the free daily limit for 120b had been reached) showing:

1. Multi-turn medical conversations, in English and in Arabic, ending in a booking
2. Questions about doctors, specializations and branches
3. An Arabic voice message being transcribed and answered

*This assistant gives general guidance only and is not a medical device.*
