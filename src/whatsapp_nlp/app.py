"""Starlette ASGI backend server for WhatsApp Group Chat NLP Analysis."""

from __future__ import annotations

import json
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .nlp_engine import analyze_chat, render_html_report, search_messages
from .parser import parse_whatsapp_bytes, parse_whatsapp_chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"
SAMPLE_DIR = PROJECT_ROOT / "sample_data"

SAMPLES_META = [
    {
        "id": "college_tech_group",
        "title": "AI & NLP Hackathon Squad",
        "subtitle": "Android Export • 8 Members • 61 Messages",
        "filename": "college_tech_group.txt",
    },
    {
        "id": "startup_team_chat",
        "title": "Acme Product Launch Team",
        "subtitle": "iOS Export • 5 Members • 25 Messages",
        "filename": "startup_team_chat.txt",
    },
]

# Simple bounded in-memory session store for search & report export
_ANALYSIS_STORE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_MAX_SESSIONS = 12


def _save_session(title: str, analysis: Dict[str, Any]) -> str:
    session_id = uuid.uuid4().hex[:12]
    _ANALYSIS_STORE[session_id] = {"title": title, "analysis": analysis}
    while len(_ANALYSIS_STORE) > _MAX_SESSIONS:
        _ANALYSIS_STORE.popitem(last=False)
    return session_id


async def index(request: Request) -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "ChatPulse NLP"})


async def list_samples(request: Request) -> JSONResponse:
    return JSONResponse({"samples": SAMPLES_META})


async def analyze_sample(request: Request) -> JSONResponse:
    body = await request.json()
    sample_id = body.get("sample_id", "college_tech_group")
    meta = next((s for s in SAMPLES_META if s["id"] == sample_id), None)
    if meta is None:
        return JSONResponse({"error": "Unknown sample dataset."}, status_code=404)

    file_path = SAMPLE_DIR / meta["filename"]
    parsed = parse_whatsapp_chat(file_path.read_text(encoding="utf-8"))
    analysis = analyze_chat(parsed)
    session_id = _save_session(meta["title"], analysis)
    return JSONResponse({"session_id": session_id, "title": meta["title"], **analysis})


async def analyze_upload(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "No file provided."}, status_code=400)

    filename = getattr(upload, "filename", "chat.txt") or "chat.txt"
    try:
        raw_bytes = await upload.read()
    finally:
        await upload.close()
    if not raw_bytes:
        return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)

    try:
        parsed = parse_whatsapp_bytes(raw_bytes, filename=filename)
        analysis = analyze_chat(parsed)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)

    title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "WhatsApp Chat"
    session_id = _save_session(title, analysis)
    return JSONResponse({"session_id": session_id, "title": title, **analysis})


async def analyze_text(request: Request) -> JSONResponse:
    body = await request.json()
    raw_text = (body.get("text") or "").strip()
    title = (body.get("title") or "Pasted WhatsApp Chat").strip()
    if not raw_text:
        return JSONResponse({"error": "Please paste WhatsApp chat text first."}, status_code=400)

    try:
        parsed = parse_whatsapp_chat(raw_text)
        analysis = analyze_chat(parsed)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)

    session_id = _save_session(title, analysis)
    return JSONResponse({"session_id": session_id, "title": title, **analysis})


async def search_endpoint(request: Request) -> JSONResponse:
    body = await request.json()
    session_id = body.get("session_id")
    entry = _ANALYSIS_STORE.get(session_id)
    if entry is None:
        return JSONResponse({"error": "Analysis session expired or not found. Please reload the chat."}, status_code=404)

    topic_raw = body.get("topic_id")
    topic_id = int(topic_raw) if topic_raw not in (None, "", "all") else None

    results = search_messages(
        entry["analysis"],
        query=body.get("query", ""),
        sender=body.get("sender", ""),
        sentiment_label=body.get("sentiment_label", ""),
        emotion=body.get("emotion", ""),
        topic_id=topic_id,
        only_questions=bool(body.get("only_questions", False)),
        only_links=bool(body.get("only_links", False)),
        limit=int(body.get("limit", 120)),
    )
    return JSONResponse({"count": len(results), "messages": results})


async def export_report(request: Request) -> Response:
    session_id = request.query_params.get("session_id", "")
    fmt = request.query_params.get("format", "html").lower()
    entry = _ANALYSIS_STORE.get(session_id)
    if entry is None:
        return JSONResponse({"error": "Session not found."}, status_code=404)

    if fmt == "json":
        payload = json.dumps({"title": entry["title"], **entry["analysis"]}, indent=2, ensure_ascii=False)
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="whatsapp_nlp_report.json"'},
        )

    html_doc = render_html_report(entry["analysis"], chat_title=entry["title"])
    return Response(
        content=html_doc,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="whatsapp_nlp_report.html"'},
    )


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/samples", list_samples, methods=["GET"]),
    Route("/api/analyze/sample", analyze_sample, methods=["POST"]),
    Route("/api/analyze/upload", analyze_upload, methods=["POST"]),
    Route("/api/analyze/text", analyze_text, methods=["POST"]),
    Route("/api/search", search_endpoint, methods=["POST"]),
    Route("/api/export/report", export_report, methods=["GET"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
