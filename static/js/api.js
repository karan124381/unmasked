// UNMASKD API Client Module

export const API_BASE = location.origin;

export class ApiError extends Error {
  constructor(message, status, data = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) throw new ApiError('Health check failed', response.status);
  return response.json();
}

export async function analyzeFile(file, onProgress) {
  const form = new FormData();
  form.append('file', file);

  // Use XMLHttpRequest for progress tracking
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/analyze`);

    xhr.upload.addEventListener('progress', (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(e.loaded / e.total);
      }
    });

    xhr.onload = () => {
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch {}

      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
      } else {
        const detail = Array.isArray(data.detail)
          ? data.detail.map(item => item.msg).join('; ')
          : data.detail;
        reject(new ApiError(detail || `Analysis request failed (HTTP ${xhr.status})`, xhr.status, data));
      }
    };

    xhr.onerror = () => reject(new ApiError('Network error', 0));
    xhr.ontimeout = () => reject(new ApiError('Request timeout', 408));

    xhr.send(form);
  });
}

export async function fetchMetrics() {
  const response = await fetch(`${API_BASE}/metrics`);
  if (!response.ok) throw new ApiError('Failed to fetch metrics', response.status);
  return response.json();
}