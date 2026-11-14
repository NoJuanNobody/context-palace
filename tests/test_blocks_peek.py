"""Floating peek card on the Blocks tab: arrow/click selection, Esc, Enter, flip, scrolled lake, themes."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

import pytest

textual = pytest.importorskip("textual")
from textual.geometry import Region  # noqa: E402

from context_palace.blocks import brick_rect  # noqa: E402
from context_palace.blocks_widgets import PeekCard, place_card  # noqa: E402
from context_palace.tui_app import BlockDetailScreen, BlocksScreen, ContextPalaceApp  # noqa: E402
from tests.test_blocks_mouse import _brick_xy, _find, _other_brick, demo  # noqa: E402,F401


def _run_sized(comps: dict, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]],
               size=(200, 52), theme: str = "light") -> None:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode=theme)

    async def _go() -> None:
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())


def _card_text(card: PeekCard) -> str:
    return "\n".join(card.render_line(y).text for y in range(card.size.height))


def _anchor(scr: BlocksScreen, ci: int, bi: int) -> Region:
    lake = scr.query_one("#blocks-lake")
    return brick_rect(scr.courses, ci, bi, scr._lake_size()[1]).translate(lake.region.offset)


def test_card_shown_on_open_and_nothing_focused(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        seen["shown"] = card.display
        seen["focused"] = scr.focused
        seen["key"] = card.content_key
        seen["want"] = scr.selected_block().node_id
        seen["text"] = _card_text(card)
        seen["name"] = scr.selected_block().name

    _run_sized(demo, scenario)
    assert seen["shown"] and seen["focused"] is None
    assert seen["key"] == seen["want"] and seen["name"] in seen["text"] and "conf" in seen["text"]


def test_arrow_changes_card_and_escape_hides_then_backs_out(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        first = card.content_key
        await pilot.press("right")
        await pilot.pause()
        await pilot.pause()
        seen["changed"] = card.content_key != first and card.content_key == scr.selected_block().node_id
        seen["focused"] = scr.focused
        await pilot.press("escape")
        await pilot.pause()
        seen["hidden"] = not card.display
        seen["still"] = type(app.screen).__name__
        await pilot.press("down")
        await pilot.pause()
        await pilot.pause()
        seen["back_on_move"] = card.display
        await pilot.press("escape")
        await pilot.press("escape")
        await pilot.pause()
        seen["after_two"] = type(app.screen).__name__

    _run_sized(demo, scenario)
    assert seen["changed"] and seen["focused"] is None
    assert seen["hidden"] and seen["still"] == "BlocksScreen"
    assert seen["back_on_move"]
    assert seen["after_two"] != "BlocksScreen"


def test_enter_opens_detail_hides_card_and_resyncs_on_return(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        await pilot.press("enter")
        await pilot.pause()
        seen["modal"] = type(app.screen).__name__
        seen["hidden"] = not card.display
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        seen["back"] = type(app.screen).__name__
        seen["shown"] = card.display

    _run_sized(demo, scenario)
    assert seen["modal"] == BlockDetailScreen.__name__ and seen["hidden"]
    assert seen["back"] == "BlocksScreen" and seen["shown"]


def test_card_is_on_screen_and_clear_of_the_brick(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        anchor = _anchor(scr, *scr.sel)
        seen["inside"] = Region(0, 0, app.size.width, app.size.height).contains_region(card.region)
        seen["overlap"] = bool(card.region.intersection(anchor).area)
        seen["right_of"] = card.region.x == anchor.right + 1 and card.region.y == anchor.y
        seen["anchor_matches_cells"] = _brick_xy(scr, *scr.sel)

    _run_sized(demo, scenario)
    assert seen["inside"] and not seen["overlap"] and seen["right_of"]


def test_card_flips_left_for_rightmost_brick(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        ci, bi = max(((c, b) for c, course in enumerate(scr.courses) for b in range(len(course))),
                     key=lambda t: (scr.courses[t[0]][t[1]].x, -t[0]))
        scr.sel = (ci, bi)
        scr._peek_enabled = True
        scr.sel_node_id = scr.selected_block().node_id
        scr.render_all()
        await pilot.pause()
        await pilot.pause()
        anchor = _anchor(scr, ci, bi)
        seen["flipped"] = card.region.right < anchor.x
        seen["inside"] = Region(0, 0, app.size.width, app.size.height).contains_region(card.region)
        seen["overlap"] = bool(card.region.intersection(anchor).area)

    _run_sized(demo, scenario, size=(124, 40))
    assert seen["flipped"] and seen["inside"] and not seen["overlap"]


def test_click_shows_card_and_second_click_opens_modal(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        await pilot.press("escape")
        await pilot.pause()
        seen["hidden"] = not card.display
        ci, bi = _other_brick(scr)
        x, y = _brick_xy(scr, ci, bi)
        await pilot.click("#blocks-lake", offset=(x, y))
        await pilot.pause()
        await pilot.pause()
        seen["shown"] = card.display and card.content_key == scr.courses[ci][bi].block.node_id
        seen["screen1"] = type(app.screen).__name__
        await pilot.click("#blocks-lake", offset=(x, y))
        await pilot.pause()
        seen["screen2"] = type(app.screen).__name__

    _run_sized(demo, scenario)
    assert seen["hidden"] and seen["shown"]
    assert seen["screen1"] == "BlocksScreen" and seen["screen2"] == BlockDetailScreen.__name__


def test_grab_hides_card_and_drop_cancel_restores(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        await pilot.press("space")
        await pilot.pause()
        seen["grab_hidden"] = not card.display
        await pilot.press("escape")  # cancels the grab, does not back out
        await pilot.pause()
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__
        seen["shown"] = card.display

    _run_sized(demo, scenario)
    assert seen["grab_hidden"] and seen["screen"] == "BlocksScreen" and seen["shown"]


def test_scrolled_lake_keeps_card_aligned_with_brick(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        pane = scr.query_one("#blocks-lake-pane")
        lake = scr.query_one("#blocks-lake")
        seen["scrollable"] = pane.max_scroll_y > 0
        for _ in range(len(scr.courses)):
            await pilot.press("down")
        await pilot.pause()
        await pilot.pause()
        seen["scrolled"] = pane.scroll_y > 0
        anchor0 = _anchor(scr, *scr.sel)
        seen["card_y_matches_cells"] = card.display and card.region.y == anchor0.y and pane.content_region.contains_region(anchor0)
        # scroll the pane away by hand: card re-anchors or hides, never floats at a stale row
        pane.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()
        anchor = _anchor(scr, *scr.sel)
        in_pane = pane.content_region.contains_region(anchor)
        seen["reanchored"] = (card.display and card.region.y == anchor.y) if in_pane else (not card.display)

    _run_sized(demo, scenario, size=(120, 22))
    assert seen["scrollable"] and seen["scrolled"]
    assert seen["card_y_matches_cells"] and seen["reanchored"]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_theme_smoke(demo: dict, theme: str) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        card = scr.query_one(PeekCard)
        seen["shown"] = card.display
        seen["light"] = scr.has_class("theme-light")
        seen["text"] = _card_text(card)

    _run_sized(demo, scenario, theme=theme)
    assert seen["shown"] and seen["light"] == (theme == "light") and "╭" in seen["text"]


def test_place_card_pure_geometry() -> None:
    b = Region(15, 10, 20, 2)
    assert place_card(b, 54, 7, 200, 50) == (36, 10)                      # right of the brick
    assert place_card(Region(100, 10, 20, 2), 54, 7, 140, 50) == (45, 10)  # flips left
    assert place_card(b, 54, 7, 200, 12)[1] == 5                           # clamped to the bottom
    x, y = place_card(Region(10, 10, 40, 2), 54, 7, 80, 50)                # no side fits -> below
    assert y == 12 and x + 54 <= 80
