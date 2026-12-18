# Evaluating your own knowledge base

Run commands from `backend/` with the environment activated, documents indexed, and Qdrant populated from the same JSON artifact. The API server need not be running. Evaluation makes paid OpenAI requests; the first run may download the local reranker.

## Build the evaluation cases

1. Open `data/vector_store.json` locally and inspect the `chunks` array. Each record has `chunk_id`, `document_name`, `section_title` and `text`. If using a custom `VECTOR_STORE_PATH`, open that file instead.
2. Write questions with clear evidence in your documents, using both exact terminology and paraphrases. Record the actual ID of a chunk that supports each question. The current retrieval evaluator accepts one expected chunk ID per question.
3. For answer evaluation, also add questions that the entire corpus cannot answer. Verify the ground truth yourself; LLM-assisted drafting is optional and should not replace manual review. Keep tuning and holdout questions separate.

Copy the templates (PowerShell):

```powershell
Copy-Item evaluation/retrieval_cases.example.json evaluation/retrieval_cases.json
Copy-Item evaluation/answer_cases.example.json evaluation/answer_cases.json
```

On macOS/Linux use `cp` instead of `Copy-Item`. Replace every placeholder in the copied files. Both files are JSON arrays. Example shapes below use imaginary data and IDs, not bundled documents.

Retrieval case:

```json
[{"question": "How is the fictional rover powered?", "expected_chunk_id": "rover_power"}]
```

Answer cases:

```json
[
  {"question": "How is the fictional rover powered?", "expected_behavior": "answer", "expected_chunk_id": "rover_power"},
  {"question": "What is the rover's launch date?", "expected_behavior": "refuse"}
]
```

Use real IDs from your own artifact, and omit `expected_chunk_id` for refusal cases. The scripts reject supported cases referencing nonexistent chunk IDs.

## Run the evaluations

```powershell
python run_hybrid_retrieval_evaluation.py
python run_answer_evaluation.py
```

Both accept `--cases path/to/your_cases.json`. Keep custom case files under ignored `evaluation/` or outside the repository.

Retrieval reports Hit@3, Top-1 and MRR@3 for dense, BM25, weighted RRF and cross-encoder reranking. Hit@3 means the designated chunk appeared among the three results; Top-1 means it ranked first; MRR@3 is mean reciprocal rank (zero for misses). A different relevant chunk may still be marked as a miss.

Answer evaluation uses the same hybrid service as the API, with its dense fallback. A supported case passes when the expected chunk is returned, citation labels refer to returned source numbers, and the exact refusal phrase is absent. A refusal passes when the standard insufficient-context phrase appears. This is a **heuristic**, not a semantic correctness or entailment measure: it does not verify that the expected source was actually cited or that the answer is factually correct. Review answers and supporting evidence manually. Treat logs, questions and expected answers as private corpus-derived data.
