"""Command-palette (ctrl+p) provider for the Blocks tab: jump to a block / context window, or read a window's X-Ray."""

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator, List, Tuple

from textual.command import DiscoveryHit, Hit, Hits, Provider


class BlocksCommands(Provider):
    """Fuzzy-find blocks and windows of the active `BlocksScreen`."""

    def _entries(self) -> Iterator[Tuple[str, str, str, Any]]:
        """(label, help, kind, callback) for every block and window."""
        scr: Any = self.screen
        if not hasattr(scr, "jump_to_block"):
            return
        blocks = getattr(scr, "_all_blocks", None) or getattr(scr, "blocks", [])
        for b in blocks:
            yield (
                b.name,
                f"{b.kind} · {b.tokens} tok · jump to block",
                "block",
                lambda nid=b.node_id: scr.jump_to_block(nid),
            )
        for w in getattr(scr, "wells", []):
            name = w.label or w.agent_id
            yield (name, f"window [{w.key}] · {w.model_id} · jump to window", "window",
                   lambda aid=w.agent_id: scr.jump_to_window(aid))
            yield (f"Read X-Ray: {name}", "open this window's Session X-Ray", "xray",
                   lambda aid=w.agent_id: scr._open_xray(aid))

    async def discover(self) -> Hits:
        for label, help_text, kind, cb in self._entries():
            if kind != "block":
                yield DiscoveryHit(label, cb, help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for label, help_text, _kind, cb in self._entries():
            score = matcher.match(label)
            if score > 0:
                yield Hit(score, matcher.highlight(label), cb, help=help_text)
