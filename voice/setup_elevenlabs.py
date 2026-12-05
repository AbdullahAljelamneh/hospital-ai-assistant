"""Create the ElevenLabs agent + its six webhook tools through the API.

Usage (reads ELEVENLABS_API_KEY and ELEVENLABS_WEBHOOK_SECRET from .env):
    python voice/setup_elevenlabs.py https://your-public-url
Creates NEW resources each run; it never edits or deletes existing agents.
"""

import json
import os
import re
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
API = "https://api.elevenlabs.io/v1/convai"
KEY = os.environ["ELEVENLABS_API_KEY"]
SECRET = os.environ["ELEVENLABS_WEBHOOK_SECRET"]
BASE = sys.argv[1].rstrip("/")
H = {"xi-api-key": KEY, "Content-Type": "application/json"}

DEPT = "emergency, internal_medicine, cardiology, orthopedics, pediatrics, radiology, laboratory, pharmacy, billing"


def s(desc):
    return {"type": "string", "description": desc}


def obj(props, required):
    return {"type": "object", "properties": props, "required": required}


TOOLS = {
    "search_knowledge": (
        "Search the hospital knowledge base (policies, visiting hours, insurance, department directory, "
        "emergency protocols). Use for ANY factual question. Answer only from what it returns.",
        obj({"query": s("The caller's question in their own words")}, ["query"]),
    ),
    "lookup_department": (
        "Get a department's phone number, open/closed status and current wait time.",
        obj({"department_id": s(f"One of: {DEPT}")}, ["department_id"]),
    ),
    "check_available_slots": (
        "List available appointment slots for a department on a date.",
        obj({"department_id": s(f"One of: {DEPT}"), "date": s("YYYY-MM-DD; omit for next business day")}, ["department_id"]),
    ),
    "schedule_appointment": (
        "Book an appointment. Only call after the caller agreed to a specific slot and gave their name.",
        obj({"department_id": s(f"One of: {DEPT}"), "date": s("YYYY-MM-DD"), "time": s("HH:MM"), "patient_name": s("Caller's full name")},
            ["department_id", "date", "time", "patient_name"]),
    ),
    "check_queue": (
        "Check how many walk-in patients are waiting in a department and the estimated wait.",
        obj({"department_id": s(f"One of: {DEPT}")}, ["department_id"]),
    ),
    "transfer_to_human": (
        "Transfer the caller to a human operator. Use immediately with urgency=critical for emergencies; "
        "use normal when the caller asks for a person, is upset, or you are unsure.",
        obj({"reason": s("Short reason for the transfer"), "urgency": s("critical, high or normal")}, ["reason", "urgency"]),
    ),
}


def post(path, body):
    r = requests.post(f"{API}/{path}", headers=H, json=body, timeout=60)
    if not r.ok:
        sys.exit(f"{path} failed {r.status_code}: {r.text[:800]}")
    return r.json()


def get(path):
    r = requests.get(f"{API}/{path}", headers=H, timeout=60)
    r.raise_for_status()
    return r.json()


existing_secret = [x for x in get("secrets")["secrets"] if x["name"] == "hospital_webhook_secret"]
secret_id = existing_secret[0]["secret_id"] if existing_secret else post(
    "secrets", {"type": "new", "name": "hospital_webhook_secret", "value": SECRET})["secret_id"]
existing_tools = {x["tool_config"]["name"]: x for x in get("tools")["tools"]}

tool_ids = []
for name, (desc, schema) in TOOLS.items():
    if name in existing_tools and existing_tools[name]["tool_config"]["api_schema"]["url"] == f"{BASE}/tools/{name}":
        tool_ids.append(existing_tools[name]["id"])
        print("reusing tool", name)
        continue
    t = post("tools", {"tool_config": {
        "type": "webhook", "name": name, "description": desc, "response_timeout_secs": 20,
        "api_schema": {
            "url": f"{BASE}/tools/{name}", "method": "POST",
            "request_headers": {"X-Webhook-Secret": {"secret_id": secret_id}},
            "request_body_schema": schema,
        },
    }})
    tool_ids.append(t["id"])
    print("tool", name, t["id"])

md = (ROOT / "docs" / "elevenlabs_setup.md").read_text(encoding="utf-8")
prompt = re.findall(r"```\n(You are the phone receptionist.*?)```", md, re.S)[0].strip()

agent = post("agents/create", {
    "name": "Hospital Receptionist (RAG)",
    "conversation_config": {
        "agent": {
            "first_message": "Hello, thank you for calling the hospital. How can I help you today?",
            "language": "en",
            "prompt": {"prompt": prompt, "llm": "gemini-2.5-flash", "tool_ids": tool_ids, "temperature": 0.2},
        },
        "tts": {"model_id": "eleven_flash_v2"},
        "language_presets": {"ar": {"overrides": {"agent": {
            "first_message": "مرحباً، شكراً لاتصالك بالمستشفى. كيف يمكنني مساعدتك؟", "language": "ar"},
            "tts": {"model_id": "eleven_flash_v2_5"}}}},
    },
})
print("AGENT_ID", agent["agent_id"])
