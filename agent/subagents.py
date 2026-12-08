"""Subagent implementations."""

import json
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from openai import OpenAI

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import LLM_MODEL_FAST, MAX_AGENT_STEPS, TEMPERATURE
from agent.emergency import find_emergency_trigger
from agent.prompts.triage_prompt import TRIAGE_PROMPT
from agent.prompts.scheduling_prompt import SCHEDULING_PROMPT
from mcp_server.hospital_tools import book_appointment, check_appointment_availability


class Urgency(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


@dataclass
class TriageResult:
    urgency: Urgency
    category: str
    reasoning: str
    recommended_department: str | None
    escalate_to_human: bool


class TriageSubagent:
    """Classifies the urgency of a caller's message."""

    def __init__(self, client: OpenAI):
        self.client = client

    def classify(self, message: str) -> TriageResult:
        trigger = find_emergency_trigger(message)
        if trigger:
            return TriageResult(
                urgency=Urgency.CRITICAL,
                category="emergency",
                reasoning=f"Keyword match: '{trigger}'",
                recommended_department="emergency",
                escalate_to_human=True,
            )

        response = self.client.chat.completions.create(
            model=LLM_MODEL_FAST,
            max_tokens=300,
            temperature=0.1,
            messages=[
                {"role": "user", "content": TRIAGE_PROMPT.format(message=message)}
            ],
        )

        try:
            raw = response.choices[0].message.content
            raw = (
                raw.strip()
                .removeprefix("```json")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
            )
            result = json.loads(raw)
            return TriageResult(
                urgency=Urgency(result["urgency"]),
                category=result["category"],
                reasoning=result["reasoning"],
                recommended_department=result.get("recommended_department"),
                escalate_to_human=result.get("escalate_to_human", False),
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            return TriageResult(
                urgency=Urgency.HIGH,
                category="unknown",
                reasoning="Failed to parse triage response — escalating for safety",
                recommended_department=None,
                escalate_to_human=True,
            )


def _tool(name: str, description: str, params: dict, required: list) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                "required": required,
            },
        },
    }


SCHEDULING_TOOLS = [
    _tool(
        "check_available_slots",
        "List open appointment slots for a department.",
        {"department_id": "Department ID", "date": "YYYY-MM-DD, optional"},
        ["department_id"],
    ),
    _tool(
        "schedule_appointment",
        "Book a slot. Only after the caller confirmed department, date, time and full name.",
        {
            "department_id": "Department ID",
            "date": "YYYY-MM-DD",
            "time": "HH:MM",
            "patient_name": "Caller's full name",
        },
        ["department_id", "date", "time", "patient_name"],
    ),
]


def _run_scheduling_tool(name: str, arguments: str) -> dict:
    functions = {
        "check_available_slots": check_appointment_availability,
        "schedule_appointment": book_appointment,
    }
    if name not in functions:
        return {"error": f"Unknown tool: {name}"}
    try:
        return functions[name](**json.loads(arguments or "{}"))
    except (json.JSONDecodeError, TypeError, AttributeError) as e:
        return {"error": f"Bad arguments for {name}: {e}"}


class SchedulingSubagent:
    """Handles appointment booking conversations."""

    def __init__(self, client: OpenAI):
        self.client = client

    def handle(
        self, message: str, context: str = "", conversation_history: list = None
    ) -> str:
        # conversation_history already ends with the current message.
        history = conversation_history or [{"role": "user", "content": message}]
        system = SCHEDULING_PROMPT.format(
            context=context, today=datetime.now().strftime("%A %Y-%m-%d")
        )
        messages = [{"role": "system", "content": system}, *history]

        for _ in range(MAX_AGENT_STEPS):
            response = self.client.chat.completions.create(
                model=LLM_MODEL_FAST,
                max_tokens=500,
                temperature=TEMPERATURE,
                messages=messages,
                tools=SCHEDULING_TOOLS,
            )
            reply = response.choices[0].message
            if not reply.tool_calls:
                return reply.content

            messages.append(reply.model_dump(exclude_none=True))
            for call in reply.tool_calls:
                result = _run_scheduling_tool(call.function.name, call.function.arguments)
                print(f"  Tool: {call.function.name} -> {result}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result),
                    }
                )

        return "I'm having trouble completing the booking. Let me connect you with a person."


class FAQSubagent:
    """Answers informational questions using RAG context."""

    def __init__(self, client: OpenAI):
        self.client = client

    def answer(self, message: str, context: str) -> str:
        response = self.client.chat.completions.create(
            model=LLM_MODEL_FAST,
            max_tokens=400,
            temperature=TEMPERATURE,
            messages=[
                {
                    "role": "system",
                    "content": """You are a hospital information assistant. Answer the caller's question 
using ONLY the provided context. If the context doesn't contain the answer, 
say so and offer to transfer to a human. Keep answers concise and phone-friendly.
Respond in the same language as the caller.""",
                },
                {
                    "role": "user",
                    "content": f"<context>\n{context}\n</context>\n\nCaller's question: {message}",
                },
            ],
        )

        return response.choices[0].message.content
