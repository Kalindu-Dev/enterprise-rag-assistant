import argparse
import os

from dotenv import load_dotenv

from app.rag.answer_evaluator import (
    evaluate_answers,
    load_answer_cases,
)
from app.rag.embeddings import EMBEDDING_MODEL
from app.rag.generator import GENERATION_MODEL
from app.rag.bm25_retriever import create_bm25_index
from app.rag.reranker import create_reranker
from app.rag.vector_store import load_vector_store
from app.rag.service import answer_question
from app.rag.qdrant_retriever import (
    retrieve_chunks_from_qdrant,
)
from app.rag.qdrant_store import (
    create_qdrant_client,
)


TOP_K = 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="evaluation/answer_cases.json", help="Path to your own evaluation JSON file")
    args = parser.parse_args()
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY was not found. "
            "Add it to the .env file."
        )

    qdrant_url = os.getenv(
        "QDRANT_URL",
        "http://localhost:6333",
    )

    collection_name = os.getenv(
        "QDRANT_COLLECTION",
        "enterprise_documents",
    )

    qdrant_client = create_qdrant_client(
        url=qdrant_url,
        api_key=os.getenv("QDRANT_API_KEY", "").strip() or None,
    )

    cases = load_answer_cases(
        args.cases
    )

    def qdrant_retriever(
        query: str,
        top_k: int,
    ) -> list[dict]:
        return retrieve_chunks_from_qdrant(
            query=query,
            client=qdrant_client,
            collection_name=collection_name,
            embedding_model=EMBEDDING_MODEL,
            top_k=top_k,
        )

    vector_store = load_vector_store(os.getenv("VECTOR_STORE_PATH", "data/vector_store.json"))
    if vector_store["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch. Regenerate the artifact.")
    known_ids = {chunk["chunk_id"] for chunk in vector_store["chunks"]}
    if not cases or any(case["expected_behavior"] == "answer" and case["expected_chunk_id"] not in known_ids for case in cases):
        raise ValueError("Use non-empty evaluation cases with chunk IDs from your current vector store.")
    bm25_index = create_bm25_index(vector_store["chunks"])
    reranker = create_reranker()

    def answerer(query: str, top_k: int) -> dict:
        return answer_question(question=query, client=qdrant_client,
            collection_name=collection_name, bm25_index=bm25_index,
            reranker=reranker, top_k=top_k, generation_model=GENERATION_MODEL)

    print("Retrieval backend: hybrid pipeline with dense fallback")
    print("Generation model:", GENERATION_MODEL)
    print("Qdrant URL:", qdrant_url)
    print("Collection:", collection_name)
    print("Embedding model:", EMBEDDING_MODEL)

    evaluation = evaluate_answers(
        cases=cases,
        retriever=qdrant_retriever,
        top_k=TOP_K,
        answerer=answerer,
    )

    print("\n" + "=" * 80)
    print("HYBRID GENERATED-ANSWER EVALUATION")
    print("=" * 80)

    for case_number, result in enumerate(
        evaluation["case_results"],
        start=1,
    ):
        print(f"\nCase {case_number}")
        print("-" * 80)
        print("Question:", result["question"])

        print(
            "Expected behavior:",
            result["expected_behavior"],
        )

        print("Answer:", result["answer"])
        print("Retrieval backend:", result["retrieval_backend"])

        print(
            "Returned source chunks:",
            result["source_chunk_ids"],
        )

        print(
            "Citations:",
            result["citation_numbers"],
        )

        if result["passed"]:
            print("Result: PASS")
        else:
            print("Result: FAIL")

            if (
                result["expected_behavior"]
                == "answer"
            ):
                print(
                    "Expected source present:",
                    result[
                        "expected_source_present"
                    ],
                )

                print(
                    "Citations valid:",
                    result["citations_valid"],
                )

                print(
                    "Unexpected refusal:",
                    result["refused"],
                )
            else:
                print(
                    "Expected refusal detected:",
                    result["refused"],
                )

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(
        "Total cases:",
        evaluation["total_cases"],
    )

    print(
        "Passed:",
        evaluation["passed_count"],
    )

    print(
        "Overall pass rate:",
        f"{evaluation['pass_rate']:.2%}",
    )

    print(
        "Supported-answer pass rate:",
        f"{evaluation['supported_pass_rate']:.2%}",
    )

    print(
        "Unsupported-question refusal rate:",
        f"{evaluation['refusal_pass_rate']:.2%}",
    )


if __name__ == "__main__":
    main()
