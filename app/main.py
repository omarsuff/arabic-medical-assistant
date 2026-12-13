"""FastAPI application: chat, voice transcription and hospital data endpoints.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs     Chat UI: http://localhost:8000/
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import ROOT_DIR, settings
from .hospital import HospitalData
from .tools import HospitalTools

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

FRONTEND_DIR = ROOT_DIR / "frontend"
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # transcription upload limit (OpenAI and Groq)

app = FastAPI(
    title="Wafa Health Group: Medical Chatbot API",
    description="Arabic/English medical assistant with RAG grounding, structured actions and voice input.",
    version="1.0.0",
)


# ---------- dependencies (created lazily so data endpoints work without an API key) ----------

@lru_cache
def get_hospital() -> HospitalData:
    return HospitalData.load(settings.hospital_path)


@lru_cache
def get_openai():
    """Client for the configured provider (OpenAI-compatible API: Groq, OpenAI, Gemini, Ollama...)."""
    if not settings.api_key:
        raise HTTPException(503, f"No API key for {settings.provider_name}. Set GROQ_API_KEY (or LLM_API_KEY) in .env - see .env.example.")
    from openai import OpenAI
    # Extra retries: free tiers return 429 when the per-minute limit is hit; the SDK waits and retries.
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url or None, max_retries=5)


def make_embedder():
    from .rag import LocalEmbedder, OpenAIEmbedder
    if settings.embedding_provider == "api":
        return OpenAIEmbedder(get_openai(), settings.embedding_model)
    return LocalEmbedder(settings.embedding_model, settings.model_cache_dir)


@lru_cache
def get_engine():
    from .chat import ChatEngine
    from .rag import KnowledgeBase

    client = get_openai()
    hospital = get_hospital()
    kb = KnowledgeBase.load(settings.kb_path, hospital.spec_by_id, make_embedder(),
                            index_path=settings.index_path,
                            cache_key=f"{settings.embedding_provider}:{settings.embedding_model}")
    kb.build()
    return ChatEngine(client, settings.chat_model, hospital, kb,
                      top_k=settings.rag_top_k, max_history=settings.max_history_messages,
                      structured_output=settings.use_json_schema)


def _openai_error(e: Exception) -> HTTPException:
    log.exception("AI provider call failed")
    return HTTPException(502, f"AI provider error: {type(e).__name__}: {e}")


# ---------- chat ----------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, examples=["I've had a headache and fever for two days"])
    session_id: str | None = Field(None, description="Omit on the first message; reuse the returned one afterwards.")


@app.post("/chat", tags=["chat"], summary="Send a text message")
def chat(req: ChatRequest) -> dict[str, Any]:
    """Returns either a medical **answer** (`type: "answer"`) or a structured **action**
    (`type: "action"`, e.g. `book_appointment`, `list_doctors`), plus the `session_id`."""
    engine = get_engine()
    session_id = req.session_id or engine.new_session_id()
    try:
        result = engine.handle(session_id, req.message.strip())
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise _openai_error(e)
    return {"session_id": session_id, **result}


@app.delete("/chat/{session_id}", tags=["chat"], summary="Clear a conversation")
def reset_chat(session_id: str) -> dict[str, str]:
    get_engine().sessions.reset(session_id)
    return {"status": "cleared", "session_id": session_id}


# ---------- voice ----------

async def _transcribe(file: UploadFile) -> str:
    audio = await file.read()
    if not audio:
        raise HTTPException(400, "Empty audio file.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio file is larger than 25 MB.")
    client = get_openai()
    try:
        result = await run_in_threadpool(
            client.audio.transcriptions.create,
            model=settings.transcribe_model,
            file=(file.filename or "audio.webm", audio, file.content_type or "application/octet-stream"),
            # No language given: the model detects Arabic or English itself.
            prompt="Medical conversation with a hospital assistant, in Arabic or English. مستشفى، أعراض، موعد، دكتور.",
        )
    except Exception as e:  # noqa: BLE001
        raise _openai_error(e)
    return (result.text or "").strip()


@app.post("/transcribe", tags=["voice"], summary="Transcribe spoken Arabic or English")
async def transcribe(file: UploadFile = File(..., description="Audio: mp3, wav, m4a, webm, ogg...")) -> dict[str, str]:
    """Returns `{"transcribed_text": ...}`. Send that text to `/chat` as a normal message."""
    return {"transcribed_text": await _transcribe(file)}


@app.post("/chat/voice", tags=["voice"], summary="Transcribe audio, then chat (one step)")
async def chat_voice(file: UploadFile = File(...), session_id: str | None = Form(None)) -> dict[str, Any]:
    text = await _transcribe(file)
    if not text:
        raise HTTPException(422, "No speech detected in the audio.")
    response = await run_in_threadpool(chat, ChatRequest(message=text, session_id=session_id))
    return {"transcribed_text": text, "response": response}


# ---------- hospital data (direct lookups, no AI involved) ----------

@app.get("/hospital", tags=["hospital data"])
def hospital_info() -> dict[str, Any]:
    h = get_hospital()
    return {**h.group, "branches": len(h.branches), "specializations": len(h.specializations), "doctors": len(h.doctors)}


@app.get("/hospital/branches", tags=["hospital data"])
def branches(specialization: str | None = None) -> dict[str, Any]:
    out = HospitalTools(get_hospital()).list_branches(specialization)
    if not out.resolved:
        raise HTTPException(404, out.feedback)
    return out.final


@app.get("/hospital/specializations", tags=["hospital data"])
def specializations(branch: str | None = None) -> dict[str, Any]:
    out = HospitalTools(get_hospital()).list_specializations(branch)
    if not out.resolved:
        raise HTTPException(404, out.feedback)
    return out.final


@app.get("/hospital/doctors", tags=["hospital data"])
def doctors(specialization: str | None = None, branch: str | None = None) -> dict[str, Any]:
    out = HospitalTools(get_hospital()).list_doctors(specialization, branch)
    if not out.resolved:
        raise HTTPException(404, out.feedback)
    return out.final


@app.get("/health", tags=["meta"])
def health() -> dict[str, Any]:
    return {"status": "ok", "provider": settings.provider_name, "api_key_configured": bool(settings.api_key),
            "chat_model": settings.chat_model, "transcribe_model": settings.transcribe_model,
            "embeddings": f"{settings.embedding_provider}:{settings.embedding_model}"}


# ---------- web UI ----------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
