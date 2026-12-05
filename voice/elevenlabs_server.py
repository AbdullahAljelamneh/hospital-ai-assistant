"""Webhook server that lets an ElevenLabs voice agent use the hospital RAG + tools.

ElevenLabs handles speech-to-text, the conversation and text-to-speech.
Whenever the caller needs facts, the ElevenLabs agent calls one of these
endpoints ("server tools"). Everything here reuses the existing project code.

Usage:
    uvicorn voice.elevenlabs_server:app --port 8000
"""

import hmac
import os
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.emergency import find_emergency_trigger  # noqa: E402
from mcp_server.hospital_tools import (  # noqa: E402
    book_appointment,
    check_appointment_availability,
    escalate_to_human,
    get_department_info,
    get_patient_queue_status,
)

app = FastAPI(title="Hospital Voice Agent Tools")


def require_secret(x_webhook_secret: str = Header(default="")) -> None:
    """Reject requests that do not carry the shared secret (fails closed)."""
    expected = os.getenv("ELEVENLABS_WEBHOOK_SECRET", "")
    if not expected:
        raise HTTPException(503, "ELEVENLABS_WEBHOOK_SECRET is not configured")
    if not hmac.compare_digest(x_webhook_secret, expected):
        raise HTTPException(401, "Invalid webhook secret")


@lru_cache(maxsize=1)
def get_retriever():
    from rag.retriever import HospitalRetriever

    return HospitalRetriever()


class KnowledgeQuery(BaseModel):
    query: str = Field(description="The caller's question, in their own words")


class DepartmentQuery(BaseModel):
    department_id: str = Field(
        description="emergency, internal_medicine, cardiology, orthopedics, "
        "pediatrics, radiology, laboratory, pharmacy or billing"
    )


class SlotsQuery(DepartmentQuery):
    date: str | None = Field(default=None, description="YYYY-MM-DD, optional")


class BookingRequest(DepartmentQuery):
    date: str = Field(description="YYYY-MM-DD")
    time: str = Field(description="HH:MM")
    patient_name: str


class TransferRequest(BaseModel):
    reason: str
    urgency: str = Field(default="normal", description="critical, high or normal")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/tools/search_knowledge", dependencies=[Depends(require_secret)])
def search_knowledge(body: KnowledgeQuery) -> dict:
    """RAG: policies, visiting hours, insurance, department directory, protocols."""
    emergency = find_emergency_trigger(body.query) is not None
    results = get_retriever().retrieve(body.query)
    out = {
        "context": get_retriever().format_context(results),
        "sources": [{"source": r.source, "section": r.section} for r in results],
    }
    if emergency:
        out["emergency"] = True
        out["instruction"] = (
            "Possible emergency. Do not continue the conversation: call "
            "transfer_to_human now with urgency=critical."
        )
    return out


@app.post("/tools/lookup_department", dependencies=[Depends(require_secret)])
def lookup_department(body: DepartmentQuery) -> dict:
    return get_department_info(body.department_id)


@app.post("/tools/check_available_slots", dependencies=[Depends(require_secret)])
def check_available_slots(body: SlotsQuery) -> dict:
    return check_appointment_availability(body.department_id, body.date)


@app.post("/tools/schedule_appointment", dependencies=[Depends(require_secret)])
def schedule_appointment(body: BookingRequest) -> dict:
    return book_appointment(
        body.department_id, body.date, body.time, body.patient_name
    )


@app.post("/tools/check_queue", dependencies=[Depends(require_secret)])
def check_queue(body: DepartmentQuery) -> dict:
    return get_patient_queue_status(body.department_id)


@app.post("/tools/transfer_to_human", dependencies=[Depends(require_secret)])
def transfer_to_human(body: TransferRequest) -> dict:
    return escalate_to_human(body.reason, body.urgency)
