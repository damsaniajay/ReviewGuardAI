"""Session-scoped classification taxonomy: a base, generic label set (shipped with the project)
merged with whatever labels a client optionally uploads for their own session. Stored as plain
JSON files, not vectors - a taxonomy is a fixed label list, not something to semantically search."""
import json
from pathlib import Path

BASE_TAXONOMY_PATH = Path("data/reference_inputs/taxonomy/topic_taxonomy.json")
SESSION_TAXONOMY_DIR = Path("data/session_taxonomies")


def _load_labels(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return [{"id": l["id"], "description": l.get("description", "")} for l in data.get("labels", []) if l.get("id")]
    except Exception:
        return []


def save_session_taxonomy(session_id, file_bytes):
    """Validate and store a client-uploaded taxonomy JSON for this session only."""
    try:
        data = json.loads(file_bytes)
    except Exception as exc:
        raise ValueError(f"Not valid JSON: {exc}")
    labels = data.get("labels")
    if not isinstance(labels, list) or not labels:
        raise ValueError("Expected a JSON object with a non-empty \"labels\" array, e.g. "
                          "{\"labels\": [{\"id\": \"MY_LABEL\", \"description\": \"...\"}]}")
    for label in labels:
        if not isinstance(label, dict) or not label.get("id"):
            raise ValueError("Each label needs at least an \"id\" field.")
    SESSION_TAXONOMY_DIR.mkdir(parents=True, exist_ok=True)
    (SESSION_TAXONOMY_DIR / f"{session_id}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(labels)


def clear_session_taxonomy(session_id):
    path = SESSION_TAXONOMY_DIR / f"{session_id}.json"
    if path.exists():
        path.unlink()


def get_taxonomy(session_id=""):
    """Base labels merged with this session's uploaded labels (session labels take precedence on
    id collision, so a client can redefine a base label's description for their own content)."""
    base = {l["id"]: l for l in _load_labels(BASE_TAXONOMY_PATH)}
    session_path = SESSION_TAXONOMY_DIR / f"{str(session_id or '')}.json"
    if session_path.exists():
        for l in _load_labels(session_path):
            base[l["id"]] = l
    return sorted(base.values(), key=lambda l: l["id"])


def has_session_taxonomy(session_id=""):
    return (SESSION_TAXONOMY_DIR / f"{str(session_id or '')}.json").exists()
