import { useState } from "react";

import { askQuestion } from "./api/questions";
import "./App.css";

// Example questions to help users get started.
const EXAMPLE_QUESTIONS = [
  "What are the key company policies?",
  "How do I request annual leave?",
  "What expenses can I claim?",
];

// Format diagnostic values and handle missing metrics.
function formatMetric(value) {
  if (
    value === null ||
    value === undefined
  ) {
    return "—";
  }

  if (typeof value === "number") {
    return value.toFixed(2);
  }

  return String(value);
}

// Display source details and retrieval scores for each chunk.
function SourceCard({ source }) {
  return (
    <article className="source-card">
      <div className="source-card__header">
        <span className="source-number">
          Source {source.source_number}
        </span>

        <span className="source-document-type">
          {source.document_name}
        </span>
      </div>

      <h3 className="source-title">
        {source.document_title}
      </h3>

      <p className="source-section">
        {source.section_title}
      </p>

      {/* Keep retrieval diagnostics collapsed by default. */}
      <details className="source-diagnostics">
        <summary>
          Retrieval diagnostics
        </summary>

        <dl className="diagnostic-grid">
          <div>
            <dt>Chunk ID</dt>
            <dd>{source.chunk_id}</dd>
          </div>

          <div>
            <dt>Reranker score</dt>
            <dd>
              {formatMetric(
                source.reranker_score,
              )}
            </dd>
          </div>

          <div>
            <dt>RRF score</dt>
            <dd>
              {formatMetric(
                source.rrf_score,
              )}
            </dd>
          </div>

          <div>
            <dt>Dense score</dt>
            <dd>
              {formatMetric(
                source.dense_score,
              )}
            </dd>
          </div>

          <div>
            <dt>BM25 score</dt>
            <dd>
              {formatMetric(
                source.bm25_score,
              )}
            </dd>
          </div>

          <div>
            <dt>Pre-rerank rank</dt>
            <dd>
              {formatMetric(
                source.pre_rerank_rank,
              )}
            </dd>
          </div>

          <div>
            <dt>Dense rank</dt>
            <dd>
              {formatMetric(
                source.dense_rank,
              )}
            </dd>
          </div>

          <div>
            <dt>BM25 rank</dt>
            <dd>
              {formatMetric(
                source.bm25_rank,
              )}
            </dd>
          </div>

          <div>
            <dt>Retrieved by</dt>
            <dd>
              {source.retrieval_sources?.length
                ? source.retrieval_sources.join(
                    ", ",
                  )
                : "—"}
            </dd>
          </div>
        </dl>
      </details>
    </article>
  );
}


// Show how much time was spent at each stage of the RAG pipeline.
function LatencyPanel({ latency }) {
  if (!latency) {
    return null;
  }

  const metrics = [
    [
      "Dense retrieval",
      latency.dense_retrieval,
    ],
    [
      "BM25 + fusion",
      latency.bm25_and_fusion,
    ],
    [
      "Reranking",
      latency.reranking,
    ],
    [
      "LLM generation",
      latency.llm_generation,
    ],
    [
      "Total",
      latency.total,
    ],
  ];

  return (
    <details className="technical-panel">
      <summary>
        Technical diagnostics
      </summary>

      <div className="latency-grid">
        {metrics.map(([label, value]) => (
          <div
            className="latency-item"
            key={label}
          >
            <span>{label}</span>

            <strong>
              {formatMetric(value)} ms
            </strong>
          </div>
        ))}
      </div>
    </details>
  );
}


function App() {
  const [question, setQuestion] =
    useState("");
  
  // Number of evidence chunks requested from the backend.
  const [topK, setTopK] =
    useState(3);

  const [result, setResult] =
    useState(null);

  const [error, setError] =
    useState("");

  const [isLoading, setIsLoading] =
    useState(false);

  async function handleSubmit(event) {
    event.preventDefault();

    const cleanedQuestion =
      question.trim();

    if (!cleanedQuestion) {
      setError(
        "Enter a question before submitting.",
      );

      return;
    }

    // Clear the previous response before starting a new request.
    setError("");
    setResult(null);
    setIsLoading(true);

    try {
      const response = await askQuestion({
        question: cleanedQuestion,
        topK,
      });

      setResult(response);
    } catch (requestError) {
      setError(
        requestError.message ||
          "An unexpected error occurred.",
      );
    } finally {
      // Re-enable the form even if the request fails.
      setIsLoading(false);
    }
  }

  // Fill the question field without submitting it automatically.
  function handleExampleQuestion(
    exampleQuestion,
  ) {
    setQuestion(exampleQuestion);
    setError("");
  }

  return (
    <main className="app-shell">
      <section className="hero">
        <div className="hero__content">
          <p className="eyebrow">
            Enterprise knowledge assistant
          </p>

          <h1>
            Ask questions across your
            company documents
          </h1>

          <p className="hero__description">
            Get reliable answers backed by relevant sources.
          </p>
        </div>

        <div
          className="status-badge"
          aria-label="RAG pipeline status"
        >
          <span className="status-dot" />
          Hybrid RAG
        </div>
      </section>

      <section className="workspace">
        <form
          className="question-form"
          onSubmit={handleSubmit}
        >
          <label
            className="question-label"
            htmlFor="question"
          >
            Ask:
          </label>

          <textarea
            id="question"
            name="question"
            rows="5"
            value={question}
            onChange={(event) =>
              setQuestion(
                event.target.value,
              )
            }
            placeholder={
              "Ask a question about your indexed documents."
            }
            disabled={isLoading}
          />

          <div className="form-footer">
            <label className="top-k-control">
              Sources

              <select
                value={topK}
                onChange={(event) =>
                  setTopK(
                    Number(
                      event.target.value,
                    ),
                  )
                }
                disabled={isLoading}
              >
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={3}>3</option>
                <option value={4}>4</option>
                <option value={5}>5</option>
              </select>
            </label>

            <button
              className="submit-button"
              type="submit"
              disabled={isLoading}
            >
              {isLoading
                ? "Searching..."
                : "Ask assistant"}
            </button>
          </div>
        </form>

        <div className="example-section">
          <span className="example-label">
            Try an example
          </span>

          <div className="example-list">
            {EXAMPLE_QUESTIONS.map(
              (exampleQuestion) => (
                <button
                  className="example-button"
                  type="button"
                  key={exampleQuestion}
                  onClick={() =>
                    handleExampleQuestion(
                      exampleQuestion,
                    )
                  }
                  disabled={isLoading}
                >
                  {exampleQuestion}
                </button>
              ),
            )}
          </div>
        </div>

        {error && (
          <div
            className="error-message"
            role="alert"
          >
            <strong>
              Request failed
            </strong>

            <span>{error}</span>
          </div>
        )}

        {isLoading && (
          <section
            className="loading-panel"
            aria-live="polite"
          >
            <div className="spinner" />

            <div>
              <strong>
                Searching the knowledge base
              </strong>

              <p>
                Retrieving, reranking, and
                generating a grounded answer.
              </p>
            </div>
          </section>
        )}

        {/* Display the answer, supporting sources and pipeline diagnostics. */}
        {result && !isLoading && (
          <section className="result-section">
            <div className="result-header">
              <div>
                <h2>{result.question}</h2>
                <p className="result-label">
                  Answer:
                </p>
              </div>

              <span className="model-badge">
                {result.generation_model}
              </span>
            </div>

            <div className="answer-panel">
              {result.answer}
            </div>

            <div className="sources-section">
              <div className="section-heading">
                <div>
                  <h2>
                    Retrieved sources
                  </h2>
                </div>

                <span className="source-count">
                  {result.sources.length}
                  {" "}
                  {result.sources.length === 1
                    ? "source"
                    : "sources"}
                </span>
              </div>

              <div className="source-list">
                {result.sources.map(
                  (source) => (
                    <SourceCard
                      key={`${source.source_number}-${source.chunk_id}`}
                      source={source}
                    />
                  ),
                )}
              </div>
            </div>

            <LatencyPanel
              latency={result.latency_ms}
            />

            <p className="backend-label">
              Retrieval backend:
              {" "}
              <code>
                {result.retrieval_backend}
              </code>
            </p>
          </section>
        )}
      </section>



    </main>
    );
}


export default App;
