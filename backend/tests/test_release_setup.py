"""Synthetic inputs only; no corpus, credentials or remote services required."""
from unittest.mock import Mock

import pytest

from app.rag.chunker import chunk_documents
from app.rag.document_loader import load_documents
from app.rag.vector_store import load_vector_store, save_vector_store
from app.rag.evaluator import evaluate_retrieval, load_retrieval_cases


def test_document_ingestion_and_artifact(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "rover.md").write_text("# Rover\n\n## Power\n\nThe fictional rover runs on solar power.", encoding="utf-8")
    (corpus / "garden.md").write_text("Orchids prefer indirect light.", encoding="utf-8")
    chunks = chunk_documents(load_documents(str(corpus)))
    assert [c["chunk_id"] for c in chunks] == ["garden_document_content", "rover_power"]
    embedded = [{**c, "embedding": [0.1, 0.2]} for c in chunks]
    path = tmp_path / "data" / "vectors.json"
    save_vector_store(embedded, str(path), "fake-model")
    assert load_vector_store(str(path))["chunks"] == embedded


def test_missing_and_duplicate_artifacts(tmp_path):
    path = tmp_path / "vectors.json"
    with pytest.raises(FileNotFoundError, match="run_indexing.py"):
        load_vector_store(str(path))
    chunk = {"chunk_id": "a", "document_name": "a.md", "document_title": "A",
             "section_title": "A", "text": "Synthetic", "embedding": [1.0]}
    save_vector_store([chunk, chunk], str(path), "fake-model")
    with pytest.raises(ValueError, match="Duplicate"):
        load_vector_store(str(path))


def test_evaluation_template_and_retrieval_metrics(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('[{"question":"Synthetic question?","expected_chunk_id":"a"}]', encoding="utf-8")
    result = evaluate_retrieval(load_retrieval_cases(str(path)), lambda q, k: [{"chunk_id": "b"}, {"chunk_id": "a"}])
    assert result["hit_rate"] == 1
    assert result["top_1_accuracy"] == 0
    assert result["mean_reciprocal_rank"] == 0.5


def test_collection_replacement_requires_opt_in():
    from app.rag.qdrant_store import reset_collection
    client = Mock()
    client.collection_exists.return_value = True
    with pytest.raises(ValueError, match="--replace"):
        reset_collection(client, "synthetic", 2)
    client.delete_collection.assert_not_called()
    client.create_collection.assert_not_called()
    reset_collection(client, "synthetic", 2, replace=True)
    client.delete_collection.assert_called_once_with(collection_name="synthetic")
    client.create_collection.assert_called_once()


def test_answer_evaluation_uses_supplied_pipeline():
    from app.rag.answer_evaluator import evaluate_answers
    from app.rag.generator import INSUFFICIENT_CONTEXT_MESSAGE
    cases = [
        {"question": "Supported?", "expected_behavior": "answer", "expected_chunk_id": "a"},
        {"question": "Unknown?", "expected_behavior": "refuse"},
    ]
    def answerer(question, top_k):
        assert top_k == 3
        if question == "Supported?":
            return {"answer": "Synthetic answer [Source 1]", "sources": [{"source_number": 1, "chunk_id": "a"}], "retrieval_backend": "hybrid"}
        return {"answer": INSUFFICIENT_CONTEXT_MESSAGE, "sources": [], "retrieval_backend": "hybrid"}
    unused = Mock(side_effect=AssertionError("Dense-only callback must not run"))
    result = evaluate_answers(cases, unused, answerer=answerer)
    assert result["pass_rate"] == 1
    assert result["case_results"][0]["retrieval_backend"] == "hybrid"
    unused.assert_not_called()
