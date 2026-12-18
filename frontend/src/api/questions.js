// Use the configured backend URL or fall back to local development.
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  "http://127.0.0.1:8000";


// Send the question and requested source count to the backend.
export async function askQuestion({
  question,
  topK = 3,
}) {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/questions`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        top_k: topK,
      }),
    },
  );

  let responseBody = null;

  try {
    responseBody = await response.json();
  } catch {
    // The server might return a non-JSON response
    // if an unexpected infrastructure error occurs.
  }

  // Pass backend error messages to the frontend when available.
  if (!response.ok) {
    const errorMessage =
      responseBody?.detail ??
      "The question could not be answered.";

    throw new Error(errorMessage);
  }

  return responseBody;
}
