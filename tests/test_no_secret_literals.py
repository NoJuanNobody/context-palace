"""Guard: no literal in tests/ may look like a real credential to secret scanners.

Use tests/fixtures/fake_secrets.py helpers (runtime-built values) instead.
"""
from __future__ import annotations

import re
from pathlib import Path

_PATTERNS = [
    "xo" + r"x[abp]-[0-9A-Za-z-]{10,}",
    "sk" + r"_(?:live|test)_[0-9A-Za-z]{10,}",
    "AK" + r"IA[0-9A-Z]{16}",
    "gh" + r"[pousr]_[0-9A-Za-z]{20,}",
    "AI" + r"za[0-9A-Za-z_-]{35}",
    "-----" + r"BEGIN [A-Z ]*PRIVATE KEY-----",
    "sk-" + r"(?:ant-|proj-|or-v1-)[0-9A-Za-z_-]{10,}",
]


def test_no_secret_shaped_literals_in_tests() -> None:
    regexes = [re.compile(p) for p in _PATTERNS]
    offenders = []
    for path in Path(__file__).parent.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for rx in regexes:
            if rx.search(text):
                offenders.append(f"{path.name}: {rx.pattern}")
    assert not offenders, offenders
