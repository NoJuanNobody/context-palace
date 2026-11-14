"""Right-click / keyboard context menu for the Blocks tab (`ContextMenu` + `Chosen`)."""

from __future__ import annotations

from typing import Any, Sequence, Tuple

from textual.binding import Binding
from textual.events import Blur
from textual.message import Message
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from context_palace.tui_view import (
    DARK_BG,
    DARK_INK,
    DARK_INK_45,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_INK_45,
)

# (action_id, label, enabled)
MenuItem = Tuple[str, str, bool]


class ContextMenu(OptionList):
    """Small popup list anchored at a screen cell; posts `Chosen` and closes on Esc / blur / outside click."""

    BINDINGS = [Binding("escape", "close_menu", "Close", show=False)]

    class Chosen(Message):
        def __init__(self, action_id: str, payload: Any) -> None:
            super().__init__()
            self.action_id = action_id
            self.payload = payload

    def __init__(self, **kw: Any) -> None:
        super().__init__(id="blocks-context-menu", **kw)
        self.payload: Any = None
        self.display = False

    @property
    def is_open(self) -> bool:
        return bool(self.display)

    def open_at(self, items: Sequence[MenuItem], payload: Any, x: int, y: int) -> None:
        """Fill the (always-mounted, normally hidden) menu, place it at screen cell (x, y) and take focus."""
        self.payload = payload
        self.clear_options()
        self.add_options([Option(label, id=aid, disabled=not enabled) for aid, label, enabled in items])
        self.styles.offset = (x, y)
        self.styles.width = max(len(label) for _, label, _ in items) + 6
        self.styles.height = len(items) + 2
        self.display = True
        first = next((i for i, (_, _, ok) in enumerate(items) if ok), None)
        self.highlighted = first
        self.focus()

    def close(self) -> None:
        if self.display:
            self.display = False

    def action_close_menu(self) -> None:
        self.close()

    def on_blur(self, event: Blur) -> None:
        self.close()

    def on_mouse_down(self, event: Any) -> None:
        event.stop()  # keep the screen's drag/right-click handling away from clicks inside the menu

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        aid = event.option.id or ""
        self.post_message(self.Chosen(aid, self.payload))  # the screen closes the menu when it handles this


CONTEXT_MENU_CSS = f"""
ContextMenu {{
    display: none;
    overlay: screen;
    constrain: inside inflect;
    width: 22;
    height: auto;
    max-height: 12;
    background: {DARK_BG};
    color: {DARK_INK};
    border: round {DARK_INK};
    padding: 0 1;
}}
ContextMenu:focus {{
    border: round {DARK_INK};
    background-tint: transparent;
}}
ContextMenu > .option-list--option-highlighted,
ContextMenu:focus > .option-list--option-highlighted,
ContextMenu > .option-list--option-hover,
ContextMenu:focus > .option-list--option-hover {{
    background: {DARK_INK};
    color: {DARK_BG};
    text-style: bold;
}}
ContextMenu > .option-list--option-disabled {{
    color: {DARK_INK_45};
}}
BlocksScreen.theme-light ContextMenu {{
    background: {LIGHT_BG};
    color: {LIGHT_INK};
    border: round {LIGHT_INK};
}}
BlocksScreen.theme-light ContextMenu:focus {{
    border: round {LIGHT_INK};
}}
BlocksScreen.theme-light ContextMenu > .option-list--option-highlighted,
BlocksScreen.theme-light ContextMenu:focus > .option-list--option-highlighted,
BlocksScreen.theme-light ContextMenu > .option-list--option-hover,
BlocksScreen.theme-light ContextMenu:focus > .option-list--option-hover {{
    background: {LIGHT_INK};
    color: {LIGHT_BG};
    text-style: bold;
}}
BlocksScreen.theme-light ContextMenu > .option-list--option-disabled {{
    color: {LIGHT_INK_45};
}}
"""
