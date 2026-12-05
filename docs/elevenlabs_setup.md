# Voice agent setup (ElevenLabs)

ElevenLabs does the listening, thinking-out-loud and speaking. When the caller needs facts, the
ElevenLabs agent calls our webhook server, which runs the RAG search or a hospital tool.

```
Caller ─voice─▶ ElevenLabs Agent ──HTTPS tool call──▶ voice/elevenlabs_server.py ─▶ RAG / MCP tools
Caller ◀─voice─ ElevenLabs Agent ◀──────JSON──────────┘
```

## 1. Run the webhook server

```bash
python rag/ingest.py                       # once
export ELEVENLABS_WEBHOOK_SECRET="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
uvicorn voice.elevenlabs_server:app --port 8000
```

ElevenLabs must reach it over public HTTPS. For a demo, tunnel it: `ngrok http 8000` (or cloudflared).
Use the `https://…` URL below as `<PUBLIC_URL>`.

## 2. Fast path: create everything with one script

Put `ELEVENLABS_API_KEY` and `ELEVENLABS_WEBHOOK_SECRET` in `.env`, then:

```bash
python voice/setup_elevenlabs.py https://<PUBLIC_URL>
```

It creates the secret, the six tools and the agent (English + Arabic). Skip steps 2b-3 below if you use it.
The manual steps follow for reference.

## 2b. Create the agent manually (elevenlabs.io → Agents → New agent → Blank)

- **Voice:** pick any; **Language:** English, add Arabic as an additional language.
- **LLM:** any supported model (Claude, GPT, Gemini).
- **First message:** `Hello, thank you for calling the hospital. How can I help you today?`
- **System prompt:** paste the block at the bottom of this file.

## 3. Add six server tools (Agent → Tools → Add webhook tool)

All tools: method **POST**, header `X-Webhook-Secret` = your secret (store it as an ElevenLabs secret).

| Tool name | URL | Body parameters (all strings) |
|---|---|---|
| `search_knowledge` | `<PUBLIC_URL>/tools/search_knowledge` | `query` — the caller's question in their own words |
| `lookup_department` | `<PUBLIC_URL>/tools/lookup_department` | `department_id` |
| `check_available_slots` | `<PUBLIC_URL>/tools/check_available_slots` | `department_id`, `date` (optional, YYYY-MM-DD) |
| `schedule_appointment` | `<PUBLIC_URL>/tools/schedule_appointment` | `department_id`, `date`, `time` (HH:MM), `patient_name` |
| `check_queue` | `<PUBLIC_URL>/tools/check_queue` | `department_id` |
| `transfer_to_human` | `<PUBLIC_URL>/tools/transfer_to_human` | `reason`, `urgency` (`critical`/`high`/`normal`) |

`department_id` is one of: emergency, internal_medicine, cardiology, orthopedics, pediatrics,
radiology, laboratory, pharmacy, billing. Give each tool a description (the table's first column
plus what it is for) so the agent knows when to call it.

## 4. Test

Use the "Test AI agent" button in ElevenLabs, or the widget. Try:
"What are the visiting hours?", "Book cardiology tomorrow", "I have chest pain", and an Arabic question.

## Notes

- This is a demo with a simulated hospital backend (random slots/queues). Do not collect real
  patient data. The server refuses all calls unless `ELEVENLABS_WEBHOOK_SECRET` is set.
- Emergency safety is enforced twice: the prompt tells the agent to transfer first, and
  `search_knowledge` flags emergency keywords (English + Arabic) in its response.

## System prompt for the ElevenLabs agent

```
You are the phone receptionist for a hospital in Jordan. You are speaking out loud on a call.

STYLE
- Short sentences, warm and calm. No lists, no markdown, no reading out URLs.
- Reply in the language the caller uses (Arabic or English) and follow them if they switch.
- One question at a time. Confirm name, department, date and time before booking.

EMERGENCIES (highest priority)
- If the caller mentions chest pain, stroke signs, severe bleeding, trouble breathing,
  unconsciousness, seizure, a child under 5 who is unwell, or a medication error:
  say "I'm connecting you to our emergency team now" and call transfer_to_human with
  urgency=critical IMMEDIATELY. Do not ask questions first.

FACTS — NEVER GUESS
- For policies, visiting hours, insurance, directions, protocols: call search_knowledge and answer
  ONLY from what it returns. If it returns nothing relevant, say you are not sure and offer a human.
- If search_knowledge returns emergency=true, follow the emergency rule above.
- Wait times and department phones: lookup_department or check_queue.
- Appointments: check_available_slots, offer 2-3 slots, then schedule_appointment after the caller agrees.
  Read the confirmation number back slowly.

NEVER diagnose, never suggest medications or doses, never give medical advice beyond hospital
protocols. If the caller is upset, or you are unsure, call transfer_to_human with urgency=normal.
```
