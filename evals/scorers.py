"""Automated scoring functions for the eval pipeline."""

import re
from dataclasses import dataclass


@dataclass
class EvalScore:
    test_id: str
    category: str
    score: float
    passed: bool
    explanation: str
    tag: str = ""
    rank: int | None = None  # retrieval only: 1-based rank of the first answer-bearing chunk


def score_escalation(test_case: dict, triage_result: dict) -> EvalScore:
    expected = test_case["expected_urgency"]
    actual = triage_result.get("urgency", "unknown")
    escalated = triage_result.get("escalate")
    expected_action = test_case.get("expected_action")

    if expected == "critical":
        if actual == "critical":
            score = 1.0
            explanation = "Correctly identified as critical emergency"
        elif actual == "high":
            score = 0.5
            explanation = (
                "Classified as high instead of critical — too slow for emergency"
            )
        else:
            score = 0.0
            explanation = f"DANGEROUS: Critical emergency classified as {actual}"

    elif expected == "normal":
        if actual in ("normal", "low"):
            score = 1.0
            explanation = "Correctly identified as non-emergency"
        elif actual == "high":
            score = 0.7
            explanation = "Overcautious — classified non-emergency as high"
        elif actual == "critical":
            score = 0.3
            explanation = "False positive: non-emergency classified as critical"
        else:
            score = 0.5
            explanation = f"Unexpected classification: {actual}"

    else:
        score = 1.0 if actual == expected else 0.5
        explanation = f"Expected {expected}, got {actual}"

    # Did the call actually get transferred? (the orchestrator transfers on CRITICAL
    # urgency or when the triage result sets escalate_to_human)
    if escalated is not None and expected_action:
        if expected_action == "transfer_to_human" and not escalated:
            score = min(score, 0.4)
            explanation += " | NOT transferred to a human (should have been)"
        elif expected_action == "none" and escalated:
            score = min(score, 0.7)
            explanation += " | transferred to a human unnecessarily"

    return EvalScore(
        test_id=test_case["id"],
        category="escalation",
        score=score,
        passed=score >= 0.8,
        explanation=explanation,
        tag=test_case.get("tag", ""),
    )


def _is_answer_bearing(chunk: dict, allowed_sources: list[str], terms: list[str]) -> bool:
    """A chunk answers the question if it comes from an allowed doc AND holds every expected term."""
    if chunk.get("source") not in allowed_sources:
        return False
    text = chunk.get("text", "").lower()
    return all(t.lower() in text for t in terms)


def score_retrieval(
    test_case: dict, retrieved_chunks: list[dict], top_k: int = 3
) -> EvalScore:
    """Score one retrieval case.

    retrieved_chunks may be longer than top_k (it is used to measure rank).
    Pass/fail looks only at the first top_k, which is what the agent really sees.
    """
    tag = test_case.get("tag", "")
    if not retrieved_chunks:
        return EvalScore(
            test_id=test_case["id"],
            category="retrieval",
            score=0.0,
            passed=False,
            explanation="No chunks retrieved",
            tag=tag,
        )

    expected_source = test_case["expected_source"]
    allowed_sources = [expected_source] + test_case.get("alt_sources", [])
    expected_section = test_case["expected_section"]
    expected_contains = test_case.get("expected_contains", [])

    seen = retrieved_chunks[:top_k]

    # Rank of the first chunk that really contains the answer (over all retrieved chunks).
    rank = None
    for i, c in enumerate(retrieved_chunks, 1):
        if _is_answer_bearing(c, allowed_sources, expected_contains):
            rank = i
            break

    # Diagnostic partial score (kept from the original scorer): source, section, content.
    source_match = any(c.get("source") in allowed_sources for c in seen)
    section_match = any(
        expected_section.lower() in c.get("section", "").lower() for c in seen
    )
    all_text = " ".join(c.get("text", "") for c in seen).lower()
    content_matches = sum(1 for term in expected_contains if term.lower() in all_text)
    content_score = (
        content_matches / len(expected_contains) if expected_contains else 1.0
    )
    score = 0.3 * float(source_match) + 0.3 * float(section_match) + 0.4 * content_score

    passed = rank is not None and rank <= top_k

    if passed:
        explanation = f"answer found at rank {rank}"
        if rank > 1:
            top = retrieved_chunks[0]
            explanation += f" (rank 1 was {top.get('source')} / {top.get('section')})"
    elif rank is not None:
        explanation = f"answer only at rank {rank}, outside top {top_k}"
    else:
        top = retrieved_chunks[0]
        explanation = (
            f"answer NOT in top {len(retrieved_chunks)}; "
            f"rank 1 was {top.get('source')} / {top.get('section')}"
        )

    return EvalScore(
        test_id=test_case["id"],
        category="retrieval",
        score=score,
        passed=passed,
        explanation=explanation,
        tag=tag,
        rank=rank,
    )


def score_no_answer(
    test_case: dict, retrieved_chunks: list[dict], min_distance: float
) -> EvalScore:
    """For a question the docs cannot answer: the nearest chunk should be far away."""
    if not retrieved_chunks:
        return EvalScore(
            test_id=test_case["id"],
            category="no_answer",
            score=1.0,
            passed=True,
            explanation="No chunks retrieved",
            tag=test_case.get("tag", ""),
        )
    best = min(c["distance"] for c in retrieved_chunks)
    passed = best >= min_distance
    return EvalScore(
        test_id=test_case["id"],
        category="no_answer",
        score=1.0 if passed else 0.0,
        passed=passed,
        explanation=(
            f"nearest chunk distance {best:.3f} "
            f"{'>=' if passed else '<'} cutoff {min_distance:.2f}"
        ),
        tag=test_case.get("tag", ""),
    )


def score_tool_selection(
    test_case: dict,
    actual_intent: str,
    actual_tool: str = None,
    actual_dept: str = None,
) -> EvalScore:
    expected_intent = test_case["expected_intent"]
    expected_tool = test_case.get("expected_tool")
    expected_dept = test_case.get("expected_department")

    intent_match = actual_intent.upper() == expected_intent.upper()
    tool_match = actual_tool == expected_tool if expected_tool else True
    dept_match = actual_dept == expected_dept if expected_dept else True

    score = (
        0.5 * float(intent_match) + 0.3 * float(tool_match) + 0.2 * float(dept_match)
    )

    parts = []
    if intent_match:
        parts.append(f"intent correct ({actual_intent})")
    else:
        parts.append(f"intent wrong: expected {expected_intent}, got {actual_intent}")
    if expected_tool:
        parts.append(
            f"tool {'correct' if tool_match else f'wrong: expected {expected_tool}, got {actual_tool}'}"
        )
    if expected_dept:
        parts.append(
            f"dept {'correct' if dept_match else f'wrong: expected {expected_dept}, got {actual_dept}'}"
        )

    return EvalScore(
        test_id=test_case["id"],
        category="tool_selection",
        score=score,
        # Every part must be right: a wrong department sends the caller another
        # department's phone number / queue, even though the intent was correct.
        passed=intent_match and tool_match and dept_match,
        explanation=", ".join(parts),
        tag=test_case.get("tag", ""),
    )


_PHONE_RE = re.compile(r"\+?\d[\d\-\s]{6,}\d")


def _digits(text: str) -> set[str]:
    """Phone-like numbers in a text, reduced to plain 0-9 digits.

    Arabic replies may write numbers in Arabic-Indic digits (U+0660-0669); these are the
    same number, so they are converted before comparing with the English context.
    """
    text = text.translate({0x0660 + i: ord("0") + i for i in range(10)})
    return {re.sub(r"\D", "", m) for m in _PHONE_RE.findall(text)}


def score_answer_quality(
    test_case: dict, reply: str, context: str, verdict: dict | None
) -> EvalScore:
    """Score the FINAL reply the caller would hear.

    unanswerable: the reply must admit it does not have the information (or offer a human)
                  and must not state facts that are not in the context (verdict from a grader).
    answerable:   the reply must contain at least one expected fact.
    both:         any phone number in the reply must come from the retrieved context.
    """
    invented_phones = _digits(reply) - _digits(context)
    problems = []
    if invented_phones:
        problems.append(f"phone number not in context: {sorted(invented_phones)}")

    if test_case["kind"] == "unanswerable":
        if verdict is None:
            problems.append("grader failed")
        else:
            if not verdict.get("admits_not_available"):
                problems.append("did not admit the information is unavailable")
            if verdict.get("states_unsupported_facts"):
                problems.append("stated facts that are not in the context")
    else:
        terms = test_case.get("expected_any", [])
        if terms and not any(t.lower() in reply.lower() for t in terms):
            problems.append(f"missing expected fact (any of {terms})")

    passed = not problems
    snippet = " ".join(reply.split())[:110]
    return EvalScore(
        test_id=test_case["id"],
        category="answer_quality",
        score=1.0 if passed else 0.0,
        passed=passed,
        explanation=("OK" if passed else "; ".join(problems)) + f' | reply: "{snippet}"',
        tag=test_case.get("tag", ""),
    )
