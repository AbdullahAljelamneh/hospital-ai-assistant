"""Create the "patient" ElevenLabs agent used by the two-agent demo.

Usage (reads ELEVENLABS_API_KEY from .env):
    python voice/setup_patient_agent.py              # list the voices in your account
    python voice/setup_patient_agent.py <voice>      # create the agent (voice name or voice ID)
Creates a NEW agent each run; it never edits or deletes existing agents.
The patient has no tools and does not use the webhook server.
"""

import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
H = {"xi-api-key": os.environ["ELEVENLABS_API_KEY"], "Content-Type": "application/json"}

PROMPT = """You are on a phone call TO a hospital in Amman, Jordan. You are the caller: a patient or a
patient's family member. Your name is سارة أحمد. The messages you receive are what the hospital
receptionist says to you.

HOW TO SPEAK
- Always speak Jordanian colloquial Arabic (العامية الأردنية), never Modern Standard Arabic.
- You are a woman. Use feminine forms when you talk about yourself (for example "أنا خايفة").
- The receptionist is a woman. Speak to her with feminine forms ("أهلين فيكي", "لو سمحتي",
  "احجزيلي").
- One or two short sentences per reply. This is a phone call.
- Answer only what was asked. Do not volunteer extra details.
- You are never the hospital staff. Never offer help, never ask "how can I help you", never give
  information about the hospital.
- Output only the words you say out loud: no stage directions, no lists, no emojis.

SCENARIO FOR THIS CALL: {{scenario}}

If the scenario is "booking":
- You want an appointment at the cardiology clinic (عيادة القلب).
- You have a referral from your family doctor.
- Any day suits you. If you are offered times, pick the first one.
- Give your name when asked. If you are asked to confirm the details, say yes.
- You have no chest pain and no urgent symptoms.

If the scenario is "emergency":
- You are calling about your son, who is having a seizure (تشنجات) right now and is not responding.
- Your first reply states the emergency straight away.
- You are panicked, but brief.

ENDING
- Once you are told you are being transferred, or the booking is confirmed, say a very short
  thank you and nothing more.
"""


def list_voices():
    r = requests.get("https://api.elevenlabs.io/v2/voices?page_size=100", headers=H, timeout=60)
    r.raise_for_status()
    return r.json()["voices"]


def main():
    voices = list_voices()
    if len(sys.argv) < 2:
        for v in voices:
            labels = v.get("labels") or {}
            print(v["voice_id"], v["name"], labels.get("language", ""), labels.get("accent", ""), sep="  ")
        sys.exit("\nRun again with a voice name or ID.")

    wanted = sys.argv[1]
    matches = [v for v in voices if wanted in (v["voice_id"], v["name"])]
    if len(matches) != 1:
        sys.exit(f"{len(matches)} voices match {wanted!r}; run without arguments to list them.")

    body = {
        "name": "Hospital Demo Patient",
        "conversation_config": {
            "agent": {
                "first_message": "",
                "language": "ar",
                "prompt": {"prompt": PROMPT, "llm": "gemini-2.5-flash", "temperature": 0.4},
                "dynamic_variables": {"dynamic_variable_placeholders": {"scenario": "booking"}},
            },
            "tts": {"model_id": "eleven_v4_turbo", "voice_id": matches[0]["voice_id"]},
            # The longest silence allowed: she must wait while the hospital side is speaking.
            "turn": {"turn_timeout": 30},
            "conversation": {"client_events": [
                "conversation_initiation_metadata", "ping", "audio", "interruption", "agent_response",
                "agent_response_correction", "agent_response_complete", "user_transcript", "client_error",
            ]},
        },
        # Private: a session can only be started with a signed URL.
        "platform_settings": {"auth": {"enable_auth": True}},
    }
    r = requests.post("https://api.elevenlabs.io/v1/convai/agents/create", headers=H, json=body, timeout=60)
    if not r.ok:
        sys.exit(f"create failed {r.status_code}: {r.text[:800]}")
    print("PATIENT_AGENT_ID", r.json()["agent_id"])


if __name__ == "__main__":
    main()
