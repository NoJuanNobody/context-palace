"""Timed-undo banner shown by BlocksScreen after a window compaction."""

from __future__ import annotations

from typing import Any, Dict, Optional

from textual.timer import Timer
from textual.widgets import Static

from context_palace.tui_view import DARK_BG, DARK_INK, LIGHT_BG, LIGHT_INK

_WARN_DARK = "#e07470"
_WARN_LIGHT = "#b0413e"

COMPACTION_BANNER_CSS = f"""
CompactionBanner {{
    display: none;
    height: auto;
    margin: 0 0 1 0;
    padding: 0 1;
    background: {DARK_BG};
    color: {DARK_INK};
    border: round {_WARN_DARK};
    border-title-color: {_WARN_DARK};
    border-subtitle-color: {_WARN_DARK};
}}
BlocksScreen.theme-light CompactionBanner {{
    background: {LIGHT_BG};
    color: {LIGHT_INK};
    border: round {_WARN_LIGHT};
    border-title-color: {_WARN_LIGHT};
    border-subtitle-color: {_WARN_LIGHT};
}}
"""


class CompactionBanner(Static):
    """Hidden by default; `show_result` displays a countdown, auto-hiding after BANNER_SECONDS."""

    BANNER_SECONDS = 12
    border_subtitle_align = "right"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_links = False
        self._remaining = 0
        self._res: Dict[str, Any] = {}
        self._timer: Optional[Timer] = None

    @property
    def active(self) -> bool:
        return bool(self.display)

    def show_result(self, res: Dict[str, Any], agent_id: str) -> None:
        self._res = res
        self._remaining = int(self.BANNER_SECONDS)
        self.border_title = f"COMPACTION · {agent_id}"
        self.border_subtitle = "\\[u] undo"
        self._paint()
        self.display = True
        self.stop()
        self._timer = self.set_interval(1.0 if self.BANNER_SECONDS >= 1 else self.BANNER_SECONDS, self._tick)

    def _paint(self) -> None:
        r = self._res
        self.update(
            f"Compacted {r.get('fused_count', 0)} blocks → capsule "
            f"({r.get('tokens_before', 0)}→{r.get('tokens_after', 0)} tok) · "
            f"\\[u] undo ({max(self._remaining, 0)}s)"
        )

    def _tick(self) -> None:
        step = 1.0 if self.BANNER_SECONDS >= 1 else self.BANNER_SECONDS
        self._remaining -= int(step) if step >= 1 else 1
        if self._remaining <= 0:
            self.hide()
        else:
            self._paint()

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def hide(self) -> None:
        self.stop()
        self.display = False
