// Thin client for the UNMASKD backend. Owns all network I/O and error normalization.

export const API_BASE = location.origin;

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) throw new ApiError("Health check failed", response.status);
  return response.json();
}

export async function analyzeFile(file) {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_BASE}/analyze`, { method: "POST", body: form });

  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }

  if (!response.ok) {
    // FastAPI validation errors return detail as an array of objects.
    const detail = Array.isArray(data.detail)
      ? data.detail.map((item) => item.msg).join("; ")
      : data.detail;
    throw new ApiError(detail || `Analysis request failed (HTTP ${response.status})`, response.status);
  }
  return data;
}
