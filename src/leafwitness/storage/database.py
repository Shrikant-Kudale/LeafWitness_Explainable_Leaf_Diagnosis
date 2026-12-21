"""SQLite history (WAL). One connection per call; never on the decision path."""
import sqlite3
from contextlib import closing
from pathlib import Path

COLS = ("id", "created_at", "class_name", "confidence", "status", "mode")


class History:
    def __init__(self, path: Path, keep: int = 500):
        self.path, self.keep = Path(path), keep
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as c, c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, created_at TEXT, class_name TEXT, "
                      "confidence REAL, status TEXT, mode TEXT)")
            c.execute("CREATE INDEX IF NOT EXISTS history_created ON history(created_at)")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def add(self, row: dict) -> None:
        with closing(self._connect()) as c, c:
            c.execute("INSERT OR REPLACE INTO history VALUES(?,?,?,?,?,?)", [row[k] for k in COLS])
            c.execute("DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY created_at DESC LIMIT ?)",
                      (self.keep,))

    def list(self) -> list[dict]:
        with closing(self._connect()) as c:
            return [dict(zip(COLS, r)) for r in c.execute("SELECT * FROM history ORDER BY created_at DESC")]

    def clear(self) -> None:
        with closing(self._connect()) as c, c:
            c.execute("DELETE FROM history")
