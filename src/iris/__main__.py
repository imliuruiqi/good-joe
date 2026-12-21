"""Allow invoking the Iris CLI via `python -m iris` (avoids Windows `iris.exe` file locking)."""

from __future__ import annotations

from iris.cli.app import app

if __name__ == "__main__":
    app()
