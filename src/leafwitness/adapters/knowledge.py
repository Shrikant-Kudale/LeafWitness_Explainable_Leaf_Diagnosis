import json
from pathlib import Path


def load_notes(path: Path) -> list[dict]:
    notes = json.loads(path.read_text())
    if len({n["id"] for n in notes}) != len(notes):
        raise ValueError("duplicate note ids in knowledge base")
    return notes
