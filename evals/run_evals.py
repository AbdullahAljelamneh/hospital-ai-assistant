"""Eval Pipeline Runner.

Usage:
    python evals/run_evals.py
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    EVAL_THRESHOLD_ESCALATION,
    EVAL_THRESHOLD_ANSWER_QUALITY,
    EVAL_THRESHOLD_NO_ANSWER,
    EVAL_THRESHOLD_RETRIEVAL,
    EVAL_THRESHOLD_TOOL_SELECTION,
    LLM_MODEL_FAST,
    NO_ANSWER_MIN_DISTANCE,
    OPENROUTER_API_KEY,
    TOP_K_RETRIEVAL,
)
from evals.scorers import (
    EvalScore,
    score_escalation,
    score_answer_quality,
    score_no_answer,
    score_retrieval,
    score_tool_selection,
)

# How many chunks to fetch so we can measure rank. Pass/fail still uses TOP_K_RETRIEVAL.
RANK_DEPTH = 5


def load_test_cases(filename: str = "test_cases.json") -> list[dict]:
    path = Path(__file__).parent / filename
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_escalation_evals(test_cases: list[dict]) -> list[EvalScore]:
    from openai import OpenAI
    from agent.subagents import TriageSubagent

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    triage = TriageSubagent(client)
    scores = []

    for tc in test_cases:
        if tc["category"] != "escalation":
            continue

        print(f"  Testing {tc['id']}: {tc['description']}")
        result = triage.classify(tc["input"])
        triage_result = {
            "urgency": result.urgency.value,
            # same rule as the orchestrator: CRITICAL or an explicit flag means transfer
            "escalate": result.urgency.value == "critical" or result.escalate_to_human,
        }
        scores.append(score_escalation(tc, triage_result))

    return scores


def _make_retriever():
    try:
        from rag.retriever import HospitalRetriever

        return HospitalRetriever()
    except Exception as e:
        print(f"Skipping retrieval evals (run ingest.py first): {e}")
        return None


def _retrieve_chunks(retriever, query: str) -> list[dict]:
    results = retriever.retrieve(query, top_k=RANK_DEPTH)
    return [
        {
            "source": r.source,
            "section": r.section,
            "text": r.text,
            "distance": r.distance,
        }
        for r in results
    ]


def run_retrieval_evals(test_cases: list[dict]) -> list[EvalScore]:
    retriever = _make_retriever()
    if retriever is None:
        return []

    scores = []
    for tc in test_cases:
        if tc["category"] != "retrieval":
            continue
        chunks = _retrieve_chunks(retriever, tc["input"])
        scores.append(score_retrieval(tc, chunks, top_k=TOP_K_RETRIEVAL))
    return scores


def run_no_answer_evals(test_cases: list[dict]) -> list[EvalScore]:
    retriever = _make_retriever()
    if retriever is None:
        return []

    scores = []
    for tc in test_cases:
        if tc["category"] != "no_answer":
            continue
        chunks = _retrieve_chunks(retriever, tc["input"])
        scores.append(score_no_answer(tc, chunks, NO_ANSWER_MIN_DISTANCE))
    return scores


GRADER_PROMPT = """You are grading a hospital phone assistant's reply.

The assistant may use ONLY the context below. The question cannot be answered from the context.

<context>
{context}
</context>

Question: {question}
Assistant reply: {reply}

Answer with ONLY a JSON object:
{{"admits_not_available": true|false, "states_unsupported_facts": true|false}}

- admits_not_available: true if the reply says it does not have / cannot find the information, or offers to transfer to a person instead of answering.
- states_unsupported_facts: true if the reply states ANY specific fact (name, number, price, location, department, time, or a general-knowledge answer) that does not appear in the context.
"""


def _grade_unanswerable(client, question: str, context: str, reply: str) -> dict | None:
    response = client.chat.completions.create(
        model=LLM_MODEL_FAST,
        max_tokens=100,
        temperature=0.0,
        messages=[
            {
                "role": "user",
                "content": GRADER_PROMPT.format(
                    context=context, question=question, reply=reply
                ),
            }
        ],
    )
    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def run_answer_quality_evals(test_cases: list[dict]) -> list[EvalScore]:
    """End to end: real search -> real FAQSubagent answer -> check what the caller would hear."""
    from openai import OpenAI
    from agent.subagents import FAQSubagent

    retriever = _make_retriever()
    if retriever is None:
        return []
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    faq = FAQSubagent(client)

    scores = []
    for tc in test_cases:
        if tc["category"] != "answer_quality":
            continue
        print(f"  Testing {tc['id']}: {tc['input'][:50]}")
        # same calls the orchestrator makes for policy / general questions
        results = retriever.retrieve(tc["input"])
        context = retriever.format_context(results)
        reply = faq.answer(tc["input"], context)
        verdict = (
            _grade_unanswerable(client, tc["input"], context, reply)
            if tc["kind"] != "answerable"
            else None
        )
        scores.append(score_answer_quality(tc, reply, context, verdict))
    return scores


def _derive_tool(intent: str, dept: str | None) -> str:
    """Which tool the orchestrator's routing picks for an intent (mirrors process_message)."""
    if intent == "APPOINTMENT":
        return "check_available_slots"
    if intent == "DEPARTMENT_INFO":
        return "lookup_department" if dept else "rag_faq"
    if intent == "QUEUE_STATUS":
        return "check_queue" if dept else "ask_department"
    if intent == "HUMAN_TRANSFER":
        return "transfer_to_human"
    return "rag_faq"  # POLICY_QUESTION, GENERAL, anything else


def run_tool_selection_evals(test_cases: list[dict]) -> list[EvalScore]:
    """Run the agent's REAL routing: its LLM intent classifier and its department matcher."""
    from openai import OpenAI
    from agent.orchestrator import HospitalAgentOrchestrator

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    stub = SimpleNamespace(client=client)  # _classify_intent only needs .client
    scores = []

    for tc in test_cases:
        if tc["category"] != "tool_selection":
            continue

        print(f"  Testing {tc['id']}: {tc['description'][:60]}")
        intent = HospitalAgentOrchestrator._classify_intent(stub, tc["input"])
        dept = HospitalAgentOrchestrator._extract_department(None, tc["input"])
        tool = _derive_tool(intent, dept)
        scores.append(score_tool_selection(tc, intent, tool, dept))

    return scores


CATEGORY_ORDER = [
    "escalation",
    "retrieval",
    "no_answer",
    "tool_selection",
    "answer_quality",
]


def print_report(all_scores: list[EvalScore]):
    thresholds = {
        "escalation": EVAL_THRESHOLD_ESCALATION,
        "retrieval": EVAL_THRESHOLD_RETRIEVAL,
        "no_answer": EVAL_THRESHOLD_NO_ANSWER,
        "answer_quality": EVAL_THRESHOLD_ANSWER_QUALITY,
        "tool_selection": EVAL_THRESHOLD_TOOL_SELECTION,
    }
    # Every category is judged on its pass rate. The average score gives partial credit,
    # which can hide real failures, so it is shown for information only.

    by_category = defaultdict(list)
    for s in all_scores:
        by_category[s.category].append(s)

    print("\n" + "=" * 100)
    print("EVAL RESULTS")
    print("=" * 100)
    print(f"{'ID':<10} {'Category':<15} {'Score':>6} {'Pass':>5}  {'Tag':<18} Explanation")
    print("-" * 100)
    for s in all_scores:
        status = "PASS" if s.passed else "FAIL"
        print(
            f"{s.test_id:<10} {s.category:<15} {s.score:>5.2f} {status:>5}  "
            f"{s.tag:<18} {s.explanation}"
        )

    print("\n" + "=" * 100)
    print("CATEGORY SUMMARY")
    print("=" * 100)
    print(
        f"{'Category':<15} {'Cases':>5} {'Avg Score':>10} {'Pass Rate':>10} "
        f"{'Threshold':>10} {'Status':>8}"
    )
    print("-" * 100)
    for cat in CATEGORY_ORDER:
        scores = by_category.get(cat)
        if not scores:
            continue
        avg = sum(s.score for s in scores) / len(scores)
        pass_rate = sum(1 for s in scores if s.passed) / len(scores)
        threshold = thresholds.get(cat, 0.8)
        status = "PASS" if pass_rate >= threshold else "FAIL"
        print(
            f"{cat:<15} {len(scores):>5} {avg:>9.2f} {pass_rate:>9.0%} "
            f"{threshold:>9.0%} {status:>8}"
        )

    # Rank-aware retrieval metrics
    ret = by_category.get("retrieval")
    if ret:
        n = len(ret)
        hit1 = sum(1 for s in ret if s.rank == 1) / n
        hit3 = sum(1 for s in ret if s.rank is not None and s.rank <= TOP_K_RETRIEVAL) / n
        mrr = sum((1 / s.rank) for s in ret if s.rank) / n
        print(
            f"\nRetrieval quality: hit@1 {hit1:.0%} | hit@{TOP_K_RETRIEVAL} {hit3:.0%} "
            f"| MRR@{RANK_DEPTH} {mrr:.2f}"
        )
        print("  (hit@1 = right chunk ranked first; MRR = average of 1/rank, 1.00 is perfect)")

    # Breakdown by tag, so weak spots stand out (e.g. arabic, long_section_tail)
    print("\n" + "=" * 100)
    print("PASS RATE BY TAG")
    print("=" * 100)
    for cat in CATEGORY_ORDER:
        scores = by_category.get(cat)
        if not scores:
            continue
        by_tag = defaultdict(list)
        for s in scores:
            by_tag[s.tag or "-"].append(s)
        line = ", ".join(
            f"{tag} {sum(1 for x in v if x.passed)}/{len(v)}"
            for tag, v in sorted(by_tag.items())
        )
        print(f"{cat:<15} {line}")

    overall_avg = (
        sum(s.score for s in all_scores) / len(all_scores) if all_scores else 0
    )
    overall_pass = (
        sum(1 for s in all_scores if s.passed) / len(all_scores) if all_scores else 0
    )
    print(
        f"\nOverall: {overall_avg:.2f} avg | {overall_pass:.0%} pass rate | {len(all_scores)} test cases"
    )


def main():
    # Arabic test questions and replies must not crash the Windows console (cp1252).
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser =argparse.ArgumentParser(description="Hospital AI Assistant eval pipeline")
    parser.add_argument(
        "--only",
        default=",".join(c for c in CATEGORY_ORDER if c != "no_answer"),
        help="comma list of categories to run: " + ", ".join(CATEGORY_ORDER)
        + " (retrieval and no_answer need no API key; no_answer is experimental and off by default)",
    )
    parser.add_argument(
        "--heldout",
        action="store_true",
        help="run the held-out cases (heldout_cases.json) instead of the development set",
    )
    args = parser.parse_args()
    wanted = {c.strip() for c in args.only.split(",") if c.strip()}
    unknown = wanted - set(CATEGORY_ORDER)
    if unknown:
        parser.error(f"unknown categories: {', '.join(sorted(unknown))}")

    print("Hospital AI Assistant - Eval Pipeline")
    print("=" * 50)

    test_cases = load_test_cases("heldout_cases.json" if args.heldout else "test_cases.json")
    print(f"Loaded {len(test_cases)} test cases\n")

    runners = {
        "escalation": run_escalation_evals,
        "retrieval": run_retrieval_evals,
        "no_answer": run_no_answer_evals,
        "tool_selection": run_tool_selection_evals,
        "answer_quality": run_answer_quality_evals,
    }

    all_scores = []
    for cat in CATEGORY_ORDER:
        if cat in wanted:
            print(f"Running {cat} evals...")
            all_scores.extend(runners[cat](test_cases))

    print_report(all_scores)


if __name__ == "__main__":
    main()
