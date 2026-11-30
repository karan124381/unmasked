"""Frontend static-asset and wiring tests.

These are structural checks (no browser): every element id referenced by the
modules must exist in the served HTML, and assets must be reachable.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"


def test_expected_assets_exist():
    for relative in (
        "css/theme.css",
        "css/app.css",
        "css/live.css",
        "js/api.js",
        "js/store.js",
        "js/app.js",
        "js/live.js",
    ):
        assert (STATIC / relative).is_file(), f"missing {relative}"


def test_index_references_modules():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert '/static/js/app.js' in html
    assert 'type="module"' in html
    assert '/static/css/theme.css' in html


def test_live_page_references_live_module():
    html = (ROOT / "live.html").read_text(encoding="utf-8")
    assert '/static/js/live.js' in html
    assert '/static/css/theme.css' in html


def test_no_inline_module_scripts_remain():
    """Behaviour must live in modules, not inline <script> blocks."""
    for name in ("index.html", "live.html"):
        html = (ROOT / name).read_text(encoding="utf-8")
        inline = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
        assert inline == [], f"{name} still has inline script blocks"


def test_app_module_defines_required_exports():
    source = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    for symbol in ("showPage", "showToast", "analyzeFile", "renderHistory"):
        assert symbol in source, f"app.js missing {symbol}"


def test_index_defines_pages_referenced_by_nav():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    for page in ("dashboard", "video", "audio", "live", "history", "reports", "performance", "technology", "about"):
        assert f'id="panel-{page}"' in html, f"missing panel-{page}"


def test_theme_defines_cyber_palette():
    css = (STATIC / "css" / "theme.css").read_text(encoding="utf-8")
    for token in ("--accent-cyan", "--accent-purple", "--bg-primary", "--danger"):
        assert token in css, f"theme.css missing {token}"


def test_app_js_references_api_module():
    source = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    assert "from './api.js'" in source
    assert "from './store.js'" in source


def test_no_corrupted_string_literals():
    """Guard against mangled quote sequences that break module parsing."""
    for name in ("app.js", "live.js", "api.js", "store.js"):
        source = (STATIC / "js" / name).read_text(encoding="utf-8")
        assert "'''" not in source, f"{name} contains a mangled triple quote"
        assert "''''" not in source, f"{name} contains a mangled quote run"


def test_escape_html_maps_quotes_to_entities():
    source = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    assert "'&amp;'" in source
    assert "&#39;" in source


def test_no_placeholder_statistics():
    """Fabricated metrics must not be hardcoded in the UI."""
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    app = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    for banned in ("this week", "Baseline: 72.3", "+12%", "+8%", "-3%"):
        assert banned not in html, f"index.html still contains placeholder {banned!r}"
    for banned in ("72.34%", "68.64%", "83.96%", "79.63%"):
        assert banned not in app, f"app.js still hardcodes {banned!r}"


def test_performance_page_uses_metrics_endpoint():
    app = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    assert "fetchMetrics" in app
    assert "renderPerformanceUnavailable" in app