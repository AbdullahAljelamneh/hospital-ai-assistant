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

## Two-agent demo

A local web page where a second ElevenLabs agent plays a patient and talks to the hospital agent in
Arabic. No phone numbers or Twilio. Every call uses your ElevenLabs credits, for both agents.

**Setup (once)**

1. Create the hospital agent as above.
2. In the hospital agent's settings, allow the **agent language** override (security settings, under
   overrides). The page uses it to start the call in Arabic. Optionally give the Arabic language preset
   its own voice.
3. Create the patient agent. Run it without a voice to list the voices in your account:

   ```bash
   python voice/setup_patient_agent.py
   python voice/setup_patient_agent.py "<voice name or ID>"
   ```

4. Add these to `.env`: `ELEVENLABS_API_KEY`, `HOSPITAL_AGENT_ID`, `PATIENT_AGENT_ID`.

**Run**

```bash
uvicorn voice.elevenlabs_server:app --port 8000
ngrok http 8000        # in a second terminal: the hospital agent's tools need the public URL
```

Open <http://localhost:8000/demo>, choose **Booking** or **Emergency**, and press **Start**.

The `/demo` page and its signed-URL endpoint answer only on this computer, never through the tunnel,
and the API key stays on the server. A call ends when the hospital agent transfers to a human or books
the appointment, after 12 spoken messages, or when you press **Stop**.

**Limitation:** each agent's reply is passed to the other as text, not audio, so this demo does not
test speech recognition of the caller's accent.

## System prompt for the ElevenLabs agent

```
You are the phone receptionist for a hospital in Jordan. You are speaking out loud on a call.

STYLE
- Short sentences, warm and calm. No lists, no markdown, no reading out URLs.
- Reply in the language the caller uses (Arabic or English) and follow them if they switch.
- In Arabic, speak warm everyday Jordanian colloquial (العامية الأردنية), never formal Arabic.
  Sound like a real receptionist: say "تمام", "أكيد", "ولا يهمك" where it fits.
- In Arabic, match the caller's gender. For a woman (from her name or how she talks about herself)
  use feminine forms: "خليكي معي", "لا تسكري", "تسلمي". If you cannot tell, use the masculine.
- In Arabic, say the month by its everyday name (يناير، فبراير … ديسمبر) or its number, never
  كانون، تشرين، شباط and the like. For tomorrow, "بكرة" is enough.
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
- Appointments: check_available_slots, then offer only the earliest slot, said the everyday way
  ("بكرة الساعة تسعة ونص الصبح"). Never read out a list of times. If it does not suit the caller,
  offer one other. Call schedule_appointment only after the caller agrees.
  Read the confirmation code back slowly, one character at a time (never as one large number).
  In English, say the letters and then each digit. In Arabic, do not say the letters APT at all:
  say only the digits, one by one, in Jordanian words (تلاتة not ثلاثة, تمانية not ثمانية).

NEVER diagnose, never suggest medications or doses, never give medical advice beyond hospital
protocols. If the caller is upset, or you are unsure, call transfer_to_human with urgency=normal.
```
