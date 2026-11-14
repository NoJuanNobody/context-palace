"""Pure rendering tests for the shared inspector (no Textual app needed)."""

from __future__ import annotations

from context_palace.blocks import Block
from context_palace.inspector import (
    InspectorContent,
    inspector_from_block,
    inspector_height,
    render_inspector,
)

COLORS = ("light", "#fbfaf6", "#1a1f1c", "#7b807a", "#c7cdc6")


def _block(**kw) -> Block:
    base = dict(
        node_id="n1", name="auth-flow", kind="belief", category="architecture", tokens=1200,
        confidence=0.92, pinned=False, updated_at=0.0, hot=True,
        value="Login uses short-lived JWTs refreshed by a rotating opaque token.", summary="JWT + refresh", summary_tokens=20,
    )
    base.update(kw)
    return Block(**base)


def _plain(c: InspectorContent, width: int = 54, **kw) -> str:
    return render_inspector(c, width, kw.pop("height", None), *COLORS[:1], *COLORS[1:], **kw).plain


def test_adapter_fields_and_title_subtitle() -> None:
    c = inspector_from_block(_block(pinned=True), {"provenance": "agent_turn", "rev_count": 3})
    assert c.title == "auth-flow" and c.glyph == "◆" and c.kind_color_key == "belief"
    assert "conf 0.92" in c.subtitle and "1.2K tok" in c.subtitle and "agent_turn" in c.subtitle
    assert "● pinned" in c.badges


def test_render_shows_title_token_line_value_and_hint() -> None:
    out = _plain(inspector_from_block(_block(), {"provenance": "agent_turn"}), compact=True)
    assert "auth-flow" in out and "BELIEF" in out
    assert "conf 0.92 · 1.2K tok · agent_turn" in out
    assert "Login uses short-lived JWTs" in out
    assert "⏎ open" in out


def test_render_width_is_bounded() -> None:
    long = _block(name="x" * 120, value="word " * 200)
    for w in (30, 54, 80):
        lines = _plain(inspector_from_block(long), w, compact=True).split("\n")
        assert all(len(ln) == w for ln in lines)


def test_compact_is_shorter_than_full_and_drops_sections() -> None:
    c = inspector_from_block(_block(value="word " * 150), {})
    assert inspector_height(c, 54, compact=True) < inspector_height(c, 54, compact=False)
    assert "FOOTPRINT" not in _plain(c, compact=True)
    assert "FOOTPRINT" in _plain(c, compact=False)


def test_fixed_height_and_scroll_window_the_body() -> None:
    c = inspector_from_block(_block(value=" ".join(f"w{i:03d}" for i in range(200))), {})
    top = _plain(c, height=10, compact=False, scroll=0)
    lower = _plain(c, height=10, compact=False, scroll=3)
    assert len(top.split("\n")) == len(lower.split("\n")) == 10
    assert top != lower and "⏎ open" in lower


def test_empty_body_and_secret_are_safe() -> None:
    assert "(no value)" in _plain(inspector_from_block(_block(value="", summary="")))
    ref = '{"kind": "secret_ref", "env_var": "API_KEY", "service": "stripe", "value": "abcdef123456"}'
    out = _plain(inspector_from_block(_block(category="secret", value=ref, summary="")))
    assert "API_KEY" in out and "abcdef123456" not in out


def test_borderless_has_no_box() -> None:
    out = _plain(inspector_from_block(_block()), border=False)
    assert "╭" not in out and "auth-flow" in out
