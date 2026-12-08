"""Central configuration for the Hospital AI Assistant."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# --- Model Config ---
LLM_MODEL = "deepseek/deepseek-chat-v3-0324"
LLM_MODEL_FAST = "deepseek/deepseek-chat-v3-0324"
TEMPERATURE = 0.3

# --- RAG Config ---
# Multilingual (Arabic + English) with a 512-token input limit. The old all-MiniLM-L6-v2 was
# English-only and read only the first 256 tokens (~190 words) of each 500-word chunk.
# e5 models need these prefixes (see rag/embeddings.py).
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_QUERY_PREFIX = "query: "
EMBEDDING_PASSAGE_PREFIX = "passage: "
CHROMA_COLLECTION = "hospital_knowledge"
CHROMA_PERSIST_DIR = "./data/chroma_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RETRIEVAL = 3

# --- Agent Config ---
MAX_AGENT_STEPS = 5
# Tier 1: clear emergencies, escalated instantly with no LLM call (see agent/emergency.py).
# Ambiguous single words ("stroke", "bleeding") are deliberately NOT here: they caused false
# alarms ("stroke rehabilitation clinic", "gum bleeding"). The LLM triage judges those.
ESCALATION_KEYWORDS = [
    "chest pain",
    "heart attack",
    "unconscious",
    "breathing difficulty",
    "seizure",
    "ألم في الصدر",
    "نوبة قلبية",
    "إغماء",
    # Arabic bleeding phrases (the bare word for "bleeding" is too ambiguous)
    "نزيف شديد",
    "نزيف حاد",
    "نزيف غزير",
    "نزيف لا يتوقف",
    "ينزف بشدة",
    "تنزف بشدة",
    # fainting / unconscious
    "اغمى عليه",
    "اغمى عليها",
    "مغمى عليه",
    "مغمى عليها",
    "فاقد الوعي",
    "فقد الوعي",
]
# Tier 1 phrases that need a little context (regular expressions, case-insensitive).
ESCALATION_PATTERNS = [
    # heavy / severe bleeding
    r"\b(heavy|severe|massive|profuse|uncontrolled|serious)\s+(vaginal\s+|internal\s+)?bleeding",
    r"\bbleeding\s+(heavily|badly|profusely|severely|a\s+lot|like\s+crazy|non-?stop)",
    r"\b(can'?t|cannot|won'?t|will\s+not|doesn'?t|does\s+not|not)\s+(\w+\s+)?stop(ping)?\b.{0,20}\bbleed",
    r"\bbleed\w*\b.{0,25}\b(won'?t|will\s+not|can'?t|cannot|doesn'?t|does\s+not|not)\s+(\w+\s+)?stop",
    # a stroke happening now, or its visible sign
    r"\b(having|suffering)\s+(a\s+)?stroke",
    r"\bface\b.{0,15}\bdroop|\bdroop\w*\s+face",
    # cannot breathe / not breathing
    r"\b(can'?t|cannot|can\s+not|unable\s+to|struggling\s+to)\s+breathe?\b",
    r"\b(not|stopped)\s+breathing\b",
    r"\b(trouble|difficulty)\s+breathing\b",
    # Arabic breathing phrases (written without hamza: the text is normalised first)
    r"(مش قادره?|ما (بقدر|بيقدر|بتقدر|عم)|مش عم|لا (استطيع|يستطيع|تستطيع))\s+(ان\s+)?[اتي]تنفس",
    r"(?<!\S)لا [يت]تنفس",
]

# --- Eval Config ---
EVAL_THRESHOLD_ESCALATION = 0.95
EVAL_THRESHOLD_RETRIEVAL = 0.80
EVAL_THRESHOLD_TOOL_SELECTION = 0.90
EVAL_THRESHOLD_NO_ANSWER = 0.80
EVAL_THRESHOLD_ANSWER_QUALITY = 0.90
# EXPERIMENTAL, not used by the agent and not in the default eval run.
# With multilingual-e5-small, answerable questions reach distance 0.208 and unanswerable ones
# start at 0.167, so no cutoff separates them. "Not in the docs" is decided by the LLM instead
# (see the answer_quality evals). Run with: python evals/run_evals.py --only no_answer
NO_ANSWER_MIN_DISTANCE = 0.60
