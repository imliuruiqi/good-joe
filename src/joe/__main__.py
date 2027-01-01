"""Allow invoking the Joe CLI via `python -m joe` (avoids Windows `joe.exe` file locking)."""

from __future__ import annotations

from joe.cli.app import app

if __name__ == "__main__":
    app()
