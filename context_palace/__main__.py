"""Allow running Context Palace via ``python -m context_palace``."""

from __future__ import annotations

import sys

from context_palace.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
