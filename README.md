<div align="center">

# 🏥 Hospital AI Knowledge Assistant

### RAG · MCP Server · Subagents · Eval Pipeline

An end-to-end AI system that handles hospital phone calls — triaging emergencies, booking appointments, answering policy questions, and routing to human operators when needed.

Built with **Retrieval-Augmented Generation**, a **Model Context Protocol** server, **multi-subagent orchestration**, and an **automated evaluation pipeline**.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![MCP](https://img.shields.io/badge/MCP-FastMCP-blueviolet?style=flat)](https://modelcontextprotocol.io)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange?style=flat)](https://www.trychroma.com)
[![LLM](https://img.shields.io/badge/LLM-DeepSeek%20V3-00A67E?style=flat)](https://openrouter.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](LICENSE)

<br>

<img src="docs/architecture.png" alt="Architecture Diagram" width="700">

</div>

---

## Demo

```
Caller: I have chest pain
Triaging...
  Urgency: critical | Reasoning: Keyword match: 'chest pain'
CRITICAL — Escalating immediately

Agent: I'm transferring you to our emergency team right away.
       Please stay on the line.
--- Call transferred to human operator ---
```

```
Caller: I want to book an appointment with cardiology
Triaging...
  Urgency: normal | Reasoning: Routine non-emergency request
Classifying intent...
  Intent: APPOINTMENT
Routing to Scheduling subagent

Agent: Understood! Let's get you scheduled for Cardiology.
       Could you please confirm:
       1. Preferred date?
       2. Your full name?
```

```
Caller: What are the visiting hours?
Triaging...
  Urgency: low | Reasoning: General informational request
Classifying intent...
  Intent: POLICY_QUESTION

Agent: General visiting hours are from 10:00 AM to 8:00 PM daily.
       ICU patients may receive visitors for 15-minute intervals
       at 11:00 AM and 5:00 PM.
```

---

## Architecture

```
                        ┌──────────────────┐
                        │   Caller Input   │
                        └────────┬─────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │      Triage Subagent          │
                  │  (keyword + LLM urgency)      │
                  └──────┬───────────┬────────────┘
                         │           │
                 critical│           │ normal/low
                         ▼           ▼
              ┌──────────────┐  ┌────────────────────┐
              │  Escalate to │  │  Intent Classifier  │
              │    Human     │  │  (LLM routing)      │
              └──────────────┘  └──┬──────┬───────┬───┘
                                   │      │       │
                    ┌──────────────┘      │       └──────────────┐
                    ▼                     ▼                      ▼
          ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────┐
          │   Scheduling    │  │   FAQ Subagent   │  │  Department /    │
          │   Subagent      │  │   (RAG-powered)  │  │  Queue Lookup    │
          └────────┬────────┘  └────────┬─────────┘  └────────┬─────────┘
                   │                    │                      │
                   ▼                    ▼                      ▼
          ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────┐
          │ Hospital Tools  │  │  ChromaDB Vector │  │ Hospital Tools   │
          │ (book, check)   │  │     Store        │  │ (dept info,      │
          └─────────────────┘  └──────────────────┘  │  queue status)   │
                                                     └──────────────────┘
```

The system follows a **triage-first** pattern — every message is assessed for urgency before any other processing. Critical emergencies (chest pain, stroke symptoms, severe bleeding) bypass all routing and escalate immediately. Non-emergency messages are classified by intent and routed to the appropriate subagent.

---

## Key Concepts Demonstrated

| Concept | Implementation | Where |
|---|---|---|
| **RAG** | Markdown → chunking → multilingual sentence-transformer embeddings → ChromaDB retrieval | `rag/` |
| **MCP Server** | Hospital tools (appointments, departments, queues, escalation) exposed via FastMCP | `mcp_server/` |
| **Subagents** | Triage, Scheduling, and FAQ agents with specialized prompts and routing logic | `agent/subagents.py` |
| **Prompt Engineering** | System prompts with safety guardrails, structured output, and medical-context rules | `agent/prompts/` |
| **Eval Pipeline** | Automated test cases with scoring for escalation, retrieval, tool selection, and answer quality | `evals/` |
| **Tool Use** | LLM intent classifier and fixed routing in the orchestrator; function calling in the scheduling subagent. The MCP server exposes the same tool functions to external clients | `agent/orchestrator.py`, `agent/subagents.py`, `mcp_server/` |

---

## Project Structure

```
hospital-ai-assistant/
├── agent/
│   ├── emergency.py                 # Instant keyword detection of clear emergencies
│   ├── orchestrator.py              # Main agent loop: triage → classify → route → respond
│   ├── subagents.py                 # TriageSubagent, SchedulingSubagent, FAQSubagent
│   └── prompts/
│       ├── system_prompt.py         # Orchestrator system prompt + routing classifier
│       ├── triage_prompt.py         # Medical urgency classification (JSON output)
│       └── scheduling_prompt.py     # Appointment booking flow
├── rag/
│   ├── ingest.py                    # Document → chunk → embed → store in ChromaDB
│   ├── embeddings.py                # Shared embedding model for ingest and search
│   ├── retriever.py                 # Semantic search over hospital knowledge base
│   └── chunker.py                   # Markdown-aware text splitting with overlap
├── mcp_server/
│   ├── server.py                    # FastMCP server exposing hospital tools
│   └── hospital_tools.py           # Tool implementations (simulated hospital backend)
├── voice/
│   ├── elevenlabs_server.py         # FastAPI webhooks: ElevenLabs voice agent → RAG + tools
│   └── setup_elevenlabs.py          # Creates the ElevenLabs agent and tools
├── evals/
│   ├── run_evals.py                 # Eval runner with category-level reporting
│   ├── scorers.py                   # Scoring functions for each eval category
│   └── test_cases.json              # 106 test cases across 5 categories
├── data/
│   └── sample_docs/                 # Hospital knowledge base: 11 Markdown documents
├── config/
│   └── settings.py                  # Central config (models, thresholds, RAG params)
├── .env.example                     # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/AbdullahAljelamneh/hospital-ai-assistant.git
cd hospital-ai-assistant

pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your OpenRouter API key
```

Get a free API key at [openrouter.ai](https://openrouter.ai/).

### 3. Ingest the Knowledge Base

```bash
python rag/ingest.py
```

This chunks the hospital documents and embeds them into a local ChromaDB vector store.

### 4. Run the Agent

```bash
python agent/orchestrator.py
```

Type messages as if you're calling the hospital. Try:
- `"I have chest pain"` → immediate emergency escalation
- `"I want to book an appointment with cardiology"` → scheduling flow
- `"What are the visiting hours?"` → RAG-powered policy answer
- `"How long is the wait at the ER?"` → queue status via the queue tool

### 5. Run Evals

```bash
python evals/run_evals.py
```

Runs 99 of the 106 test cases (escalation, retrieval, tool selection, answer quality). The 7 `no_answer` cases are experimental: run them with `--only no_answer`. Retrieval needs no API key.

### 6. Start the MCP Server (standalone)

```bash
python mcp_server/server.py
```

Exposes hospital tools via MCP stdio transport for integration with any MCP-compatible client.

### 7. Talk to it (ElevenLabs voice agent)

```bash
export ELEVENLABS_WEBHOOK_SECRET="a-long-random-string"
uvicorn voice.elevenlabs_server:app --port 8000
```

An ElevenLabs agent handles the voice; its tools call `voice/elevenlabs_server.py`, which runs the RAG search and hospital tools. Full walkthrough and agent prompt: [`docs/elevenlabs_setup.md`](docs/elevenlabs_setup.md).

---

## Eval Pipeline

The eval system tests four dimensions:

**Escalation Accuracy** — Does the system correctly identify emergencies? A false negative (missing a heart attack) is catastrophic; a false positive (over-triaging a headache) is merely inefficient. The scoring reflects this asymmetry.

**Retrieval Relevance** — Does RAG pull the right documents? Scored on source match, section match, and expected content presence.

**Tool Selection** — Does the agent route to the correct tool? Tested across appointment booking, queue checks, department lookups, and human transfers.

**Answer Quality** — Does the final reply use the documents, and admit when they don't have the answer?

```
Category        Cases  Avg Score  Pass Rate  Threshold   Status
escalation         26      1.00      100%       95%     PASS
retrieval          40      0.96      100%       80%     PASS
tool_selection     16      1.00      100%       90%     PASS
answer_quality     17      1.00      100%       90%     PASS
```

Results from one run on 2026-12-08. LLM-based categories can vary between runs. These cases were used during development, including as regression checks for earlier bugs, so the scores show that known cases still work, not how the system performs on unseen input.

### Held-out cases

18 further cases in `evals/heldout_cases.json` were written by OpenAI Codex from the hospital documents and a format description (including intent, department and tool names), without access to the code or the development cases. Run them with `python evals/run_evals.py --heldout`. First run, 2026-12-08:

| Category | Passed |
|---|---|
| escalation | 7 / 7 |
| tool_selection | 3 / 5 |
| answer_quality | 5 / 6 |
| **Total** | **15 / 18 (83%)** |

The three failures: a question about a cancellation fee was routed to booking; a billing caller asking for a person was transferred without the department being identified; and one correct Arabic answer was marked wrong because the scorer expected the English wording. The code has not been changed in response to these cases. The sample is small, so treat the figures as indicative.

---

## Safety Guardrails

The system enforces non-negotiable safety rules:

- **Never diagnoses** medical conditions
- **Never recommends** specific medications or dosages
- **Never delays** emergency escalation to gather more information
- **Immediately escalates** clear emergency phrases (chest pain, heart attack, can't breathe, seizure, ألم في الصدر, اغمى عليه) without an LLM call, in English and Arabic. Ambiguous words such as "stroke" or "bleeding" are judged in context by the LLM
- **Fails safe** — if triage JSON parsing fails, defaults to `high` urgency + human escalation
- The LLM prompts ask for escalation when a young child is seriously unwell or a medication error is reported

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | DeepSeek V3 via [OpenRouter](https://openrouter.ai) |
| Embeddings | `intfloat/multilingual-e5-small` (sentence-transformers) |
| Vector Store | ChromaDB (persistent, local) |
| MCP Server | FastMCP (stdio transport) |
| Orchestration | Custom Python agent with subagent routing |
| Config | python-dotenv + centralized `settings.py` |

---

## Bilingual Support

The system handles both **English** and **Arabic** (including Jordanian dialect):

- Escalation keywords include Arabic equivalents (ألم في الصدر، نوبة قلبية، نزيف شديد، إغماء), with spelling variants such as a missing hamza
- Department keywords support Arabic (طوارئ، باطنية، قلب، عظام، أطفال، أشعة، مختبر، صيدلية)
- The LLM responds in whichever language the caller uses
- Eval suite includes Arabic test cases

---

## License

MIT

---

<div align="center">
<sub>Built by <a href="https://github.com/AbdullahAljelamneh">Abdullah Aljelamneh</a> — Biomedical Engineering × AI/ML</sub>
</div>
