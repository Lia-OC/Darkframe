"""Entry point: `python -m darkframe.app` or the `darkframe` script."""
from __future__ import annotations

import sys


def main():
    from .ui.main_window import run
    return run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
