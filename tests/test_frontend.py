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