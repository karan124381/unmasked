// UNMASKD Local Storage Module

const KEY = 'unmaskd_history';
const MAX_ITEMS = 20;
const SETTINGS_KEY = 'unmaskd_settings';

export function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(KEY) || '[]');
  } catch {
    return [];
  }
}

export function saveHistory(items) {
  const summaries = items.slice(0, MAX_ITEMS).map(({ data, ...summary }) => summary);
  try {
    localStorage.setItem(KEY, JSON.stringify(summaries));
  } catch {
    // Storage full or disabled
  }
  return summaries;
}

export function clearHistory() {
  localStorage.removeItem(KEY);
}

export function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}');
  } catch {
    return {};
  }
}

export function saveSettings(settings) {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Storage full
  }
}