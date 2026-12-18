import json
from collections.abc import Callable
from pathlib import Path


RetrieverFunction = Callable[
    [str, int],
    list[dict],
]


def load_retrieval_cases(
    file_path: str,
) -> list[dict]:
    """
    Load retrieval evaluation cases from a JSON file.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {file_path}"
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
            "The evaluation file must contain a JSON list."
        )

    for case_number, case in enumerate(
        cases,
        start=1,
    ):
        required_fields = {
            "question",
            "expected_chunk_id",
        }

        missing_fields = (
            required_fields - case.keys()
        )

        if missing_fields:
            raise ValueError(
                f"Evaluation case {case_number} is missing "
                f"required fields: {sorted(missing_fields)}"
            )

    return cases


def evaluate_retrieval_case(
    case: dict,
    retriever: RetrieverFunction,
    top_k: int,
) -> dict:
    """
    Evaluate one question using the supplied retriever.
    """
    retrieved_chunks = retriever(
        case["question"],
        top_k,
    )

    retrieved_chunk_ids = [
        chunk["chunk_id"]
        for chunk in retrieved_chunks
    ]

    expected_chunk_id = case[
        "expected_chunk_id"
    ]

    expected_rank = None

    if expected_chunk_id in retrieved_chunk_ids:
        expected_rank = (
            retrieved_chunk_ids.index(
                expected_chunk_id
            )
            + 1
        )

    hit = expected_rank is not None

    reciprocal_rank = (
        1 / expected_rank
        if expected_rank is not None
        else 0.0
    )

    return {
        "question": case["question"],
        "expected_chunk_id": expected_chunk_id,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "expected_rank": expected_rank,
        "hit": hit,
        "reciprocal_rank": reciprocal_rank,
    }


def evaluate_retrieval(
    cases: list[dict],
    retriever: RetrieverFunction,
    top_k: int = 3,
) -> dict:
    """
    Evaluate the supplied retriever over all test cases.
    """
    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if not cases:
        raise ValueError(
            "At least one evaluation case is required."
        )

    case_results = []

    for case in cases:
        result = evaluate_retrieval_case(
            case=case,
            retriever=retriever,
            top_k=top_k,
        )

        case_results.append(result)

    total_cases = len(case_results)

    hit_count = sum(
        1
        for result in case_results
        if result["hit"]
    )

    top_1_count = sum(
        1
        for result in case_results
        if result["expected_rank"] == 1
    )

    mean_reciprocal_rank = sum(
        result["reciprocal_rank"]
        for result in case_results
    ) / total_cases

    return {
        "top_k": top_k,
        "total_cases": total_cases,
        "hit_count": hit_count,
        "hit_rate": hit_count / total_cases,
        "top_1_accuracy": (
            top_1_count / total_cases
        ),
        "mean_reciprocal_rank": (
            mean_reciprocal_rank
        ),
        "case_results": case_results,
    }
