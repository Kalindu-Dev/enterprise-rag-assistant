import json
import re
from collections.abc import Callable
from pathlib import Path

from app.rag.generator import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    generate_grounded_answer,
)
from app.rag.evaluator import RetrieverFunction


VALID_BEHAVIORS = {
    "answer",
    "refuse",
}


def load_answer_cases(file_path: str) -> list[dict]:
    """
    Load generated-answer evaluation cases from JSON.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Answer evaluation file not found: {file_path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Expected an evaluation file, got: {file_path}"
        )

    cases = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(cases, list):
        raise ValueError(
            "The answer evaluation file must contain a JSON list."
        )

    for case_number, case in enumerate(cases, start=1):
        required_fields = {
            "question",
            "expected_behavior",
        }

        missing_fields = required_fields - case.keys()

        if missing_fields:
            raise ValueError(
                f"Answer case {case_number} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        expected_behavior = case["expected_behavior"]

        if expected_behavior not in VALID_BEHAVIORS:
            raise ValueError(
                f"Answer case {case_number} has an invalid "
                f"expected_behavior: {expected_behavior}"
            )

        if (
            expected_behavior == "answer"
            and "expected_chunk_id" not in case
        ):
            raise ValueError(
                f"Answer case {case_number} must include "
                "'expected_chunk_id'."
            )

    return cases


def extract_citation_numbers(answer: str) -> list[int]:
    """
    Extract citation numbers such as 1 and 2 from labels
    like [Source 1] and [Source 2].
    """

    matches = re.findall(
        r"\[Source\s+(\d+)\]",
        answer,
        flags=re.IGNORECASE,
    )

    return [
        int(match)
        for match in matches
    ]


def evaluate_answer_case(
    case: dict,
    retriever: RetrieverFunction,
    top_k: int,
    answerer: Callable[[str, int], dict] | None = None,
) -> dict:
    """
    Evaluate one question through the complete RAG pipeline.
    """

    if answerer is None:
        retrieved_chunks = retriever(case["question"], top_k)
        generated_result = generate_grounded_answer(
            query=case["question"], retrieved_chunks=retrieved_chunks,
        )
    else:
        generated_result = answerer(case["question"], top_k)

    answer = generated_result["answer"]
    sources = generated_result["sources"]

    citation_numbers = extract_citation_numbers(answer)

    available_source_numbers = {
        source["source_number"]
        for source in sources
    }

    citations_present = bool(citation_numbers)

    citations_valid = (
        citations_present
        and set(citation_numbers).issubset(
            available_source_numbers
        )
    )

    source_chunk_ids = [
        source["chunk_id"]
        for source in sources
    ]

    refused = (
        INSUFFICIENT_CONTEXT_MESSAGE.lower()
        in answer.lower()
    )

    expected_behavior = case["expected_behavior"]
    expected_source_present = None

    if expected_behavior == "answer":
        expected_chunk_id = case["expected_chunk_id"]

        expected_source_present = (
            expected_chunk_id in source_chunk_ids
        )

        passed = (
            expected_source_present
            and citations_valid
            and not refused
        )

    else:
        expected_chunk_id = None
        passed = refused

    return {
        "question": case["question"],
        "expected_behavior": expected_behavior,
        "expected_chunk_id": expected_chunk_id,
        "answer": answer,
        "source_chunk_ids": source_chunk_ids,
        "citation_numbers": citation_numbers,
        "citations_present": citations_present,
        "citations_valid": citations_valid,
        "expected_source_present": expected_source_present,
        "refused": refused,
        "passed": passed,
        "retrieval_backend": generated_result.get("retrieval_backend", "dense"),
    }


def evaluate_answers(
    cases: list[dict],
    retriever: RetrieverFunction,
    top_k: int = 3,
    answerer: Callable[[str, int], dict] | None = None,
) -> dict:
    """
    Evaluate all generated-answer cases.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not cases:
        raise ValueError(
            "At least one answer evaluation case is required."
        )

    case_results = []

    for case in cases:
        result = evaluate_answer_case(
            case=case,
            retriever=retriever,
            top_k=top_k,
            answerer=answerer,
        )

        case_results.append(result)

    supported_results = [
        result
        for result in case_results
        if result["expected_behavior"] == "answer"
    ]

    refusal_results = [
        result
        for result in case_results
        if result["expected_behavior"] == "refuse"
    ]

    passed_count = sum(
        1
        for result in case_results
        if result["passed"]
    )

    supported_pass_count = sum(
        1
        for result in supported_results
        if result["passed"]
    )

    refusal_pass_count = sum(
        1
        for result in refusal_results
        if result["passed"]
    )

    return {
        "top_k": top_k,
        "total_cases": len(case_results),
        "passed_count": passed_count,
        "pass_rate": passed_count / len(case_results),
        "supported_case_count": len(supported_results),
        "supported_pass_rate": (
            supported_pass_count / len(supported_results)
            if supported_results
            else 0.0
        ),
        "refusal_case_count": len(refusal_results),
        "refusal_pass_rate": (
            refusal_pass_count / len(refusal_results)
            if refusal_results
            else 0.0
        ),
        "case_results": case_results,
    }
