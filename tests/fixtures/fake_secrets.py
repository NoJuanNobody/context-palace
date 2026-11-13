"""Synthetic credentials for scanner/scrubber tests.

Every value is built at runtime from a provider prefix plus an obviously fake
body (repeated filler characters), so no source line in the repository looks
like a real credential to secret scanners such as GitHub push protection.
The prefixes are assembled from fragments for the same reason.
"""
from __future__ import annotations


def _p(*parts: str) -> str:
    return "".join(parts)


def fake_slack_token(fill: str = "0") -> str:
    return _p("xo", "xb-") + fill * 12 + "-" + fill * 13 + "-" + "x" * 16


def fake_stripe_key(fill: str = "0") -> str:
    return _p("sk", "_li", "ve_") + fill * 24


def fake_github_pat(fill: str = "0") -> str:
    return _p("gh", "p_") + fill * 36


def fake_aws_key(fill: str = "0") -> str:
    return _p("AK", "IA") + fill * 16


def fake_anthropic_key(fill: str = "0") -> str:
    return _p("sk-", "ant-", "api03-") + fill * 40


def fake_openai_key(fill: str = "0") -> str:
    return _p("sk-", "proj-") + fill * 40


def fake_openrouter_key(fill: str = "0") -> str:
    return _p("sk-", "or-", "v1-") + fill * 40
