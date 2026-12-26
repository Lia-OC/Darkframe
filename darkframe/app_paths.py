"""Platform-appropriate per-user application data paths (100% local)."""
from __future__ import annotations

import os


def app_data_root() -> str:
    """Return the per-user Darkframe data directory (created lazily by callers)."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif os.sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "Darkframe")
