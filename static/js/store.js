// Local report history. Persists summaries only (no per-frame payloads) to stay under storage quotas.

const KEY = "unmaskd_history";
const MAX_ITEMS = 20;

export function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(KEY) || "[]");
  } catch {
    return [];
  }
}

export function saveHistory(items) {
  const summaries = items.slice(0, MAX_ITEMS).map(({ data, ...summary }) => summary);
  try {
    localStorage.setItem(KEY, JSON.stringify(summaries));
  } catch {
    // Storage full or disabled: history is non-essential, so the analysis still succeeds.
  }
  return summaries;
}

export function clearHistory() {
  localStorage.removeItem(KEY);
}
