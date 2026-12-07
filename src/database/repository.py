import json
from pathlib import Path
from sqlalchemy import create_engine, text
from src.config import settings

Path("./data").mkdir(exist_ok=True)
engine = create_engine(settings.database_url, future=True)

with engine.begin() as conn:
    conn.execute(text("PRAGMA journal_mode=WAL"))


def _table_has_column(conn, table, column):
    rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
    return any(r[1] == column for r in rows)


def _migrate_to_session_scoped(conn, table, create_sql, copy_columns):
    """One-time rebuild: table -> table with (session_id, review_id) as the real primary key.
    Two different concurrent sessions can otherwise use the same plain review_id (e.g. "R1" from
    two different uploaded CSVs) and silently overwrite each other's row under the old bare
    review_id PRIMARY KEY - this must be a real primary key, not just an added filter column,
    since SQLite's own uniqueness enforcement is what actually prevents that collision.
    Existing rows (from before this migration) get session_id='' - a session id no real client
    session ever has, so they become harmless, invisible-to-everyone orphans rather than being lost."""
    exists = conn.execute(text(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=:t"), {"t": table}
    ).fetchone()
    if not exists:
        conn.execute(text(create_sql))
        return
    if _table_has_column(conn, table, "session_id"):
        return  # already migrated
    conn.execute(text(f"ALTER TABLE {table} RENAME TO {table}_old"))
    conn.execute(text(create_sql))
    old_cols = ", ".join(copy_columns)
    conn.execute(text(f"INSERT INTO {table}(session_id, {old_cols}) SELECT '', {old_cols} FROM {table}_old"))
    conn.execute(text(f"DROP TABLE {table}_old"))


with engine.begin() as conn:
    _migrate_to_session_scoped(conn, "reviews", """
    CREATE TABLE reviews (
      session_id TEXT NOT NULL DEFAULT '',
      review_id TEXT NOT NULL,
      review_json TEXT NOT NULL,
      created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (session_id, review_id)
    )""", ["review_id", "review_json", "created_at"])

    _migrate_to_session_scoped(conn, "assessments", """
    CREATE TABLE assessments (
      session_id TEXT NOT NULL DEFAULT '',
      review_id TEXT NOT NULL,
      result_json TEXT NOT NULL,
      created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (session_id, review_id)
    )""", ["review_id", "result_json", "created_at"])

    _migrate_to_session_scoped(conn, "human_reviews", """
    CREATE TABLE human_reviews (
      session_id TEXT NOT NULL DEFAULT '',
      review_id TEXT NOT NULL,
      edited_result_json TEXT NOT NULL,
      report_text TEXT NOT NULL DEFAULT '',
      decision TEXT NOT NULL DEFAULT 'PENDING',
      decision_reason TEXT NOT NULL DEFAULT '',
      reviewer TEXT NOT NULL DEFAULT '',
      submission_status TEXT NOT NULL DEFAULT 'NOT_SUBMITTED',
      external_case_reference TEXT NOT NULL DEFAULT '',
      external_outcome TEXT NOT NULL DEFAULT '',
      updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (session_id, review_id)
    )""", ["review_id", "edited_result_json", "report_text", "decision", "decision_reason",
           "reviewer", "submission_status", "external_case_reference", "external_outcome", "updated_at"])

    conn.execute(text("""
    CREATE TABLE IF NOT EXISTS audit_events (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id TEXT NOT NULL DEFAULT '',
      review_id TEXT NOT NULL,
      event_type TEXT NOT NULL,
      actor TEXT NOT NULL DEFAULT '',
      event_json TEXT NOT NULL,
      created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )"""))
    if not _table_has_column(conn, "audit_events", "session_id"):
        conn.execute(text("ALTER TABLE audit_events ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"))

    conn.execute(text("""
    CREATE TABLE IF NOT EXISTS feedback (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id TEXT NOT NULL DEFAULT '',
      review_id TEXT NOT NULL,
      review_text TEXT NOT NULL,
      organization TEXT NOT NULL DEFAULT '',
      corrected_classification_json TEXT NOT NULL,
      corrected_assessment_json TEXT NOT NULL,
      decision TEXT NOT NULL,
      created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )"""))
    if not _table_has_column(conn, "feedback", "session_id"):
        conn.execute(text("ALTER TABLE feedback ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"))

# Best-effort migration for databases created by the earlier Amazon-specific POC schema.
with engine.begin() as conn:
    for old, new in (("amazon_case_reference", "external_case_reference"), ("amazon_outcome", "external_outcome")):
        try: conn.execute(text(f"ALTER TABLE human_reviews ADD COLUMN {new} TEXT NOT NULL DEFAULT ''"))
        except Exception: pass
        try: conn.execute(text(f"UPDATE human_reviews SET {new}={old} WHERE {new}=''"))
        except Exception: pass

def save_review(review, session_id=""):
    with engine.begin() as conn:
        conn.execute(text("""
        INSERT INTO reviews(session_id, review_id, review_json) VALUES(:sid,:id,:data)
        ON CONFLICT(session_id, review_id) DO UPDATE SET review_json=excluded.review_json
        """), {"sid": session_id, "id": review.review_id, "data": review.model_dump_json()})

def save_assessment(review_id, result, session_id=""):
    with engine.begin() as conn:
        conn.execute(text("""
        INSERT INTO assessments(session_id, review_id, result_json) VALUES(:sid,:id,:data)
        ON CONFLICT(session_id, review_id) DO UPDATE SET result_json=excluded.result_json
        """), {"sid": session_id, "id": review_id, "data": json.dumps(result, ensure_ascii=False)})
        # Create initial editable snapshot once; never overwrite an existing human-edited version.
        existing = conn.execute(
            text("SELECT review_id FROM human_reviews WHERE review_id=:id AND session_id=:sid"),
            {"id": review_id, "sid": session_id}
        ).fetchone()
        if not existing:
            conn.execute(text("""
            INSERT INTO human_reviews(session_id, review_id,edited_result_json,report_text)
            VALUES(:sid,:id,:result,:report)
            """), {"sid": session_id, "id": review_id, "result": json.dumps(result, ensure_ascii=False), "report": ""})
        conn.execute(text("""
        INSERT INTO audit_events(session_id, review_id,event_type,actor,event_json)
        VALUES(:sid,:id,'AI_ASSESSMENT_CREATED','system',:payload)
        """), {"sid": session_id, "id": review_id, "payload": json.dumps({"assessment": result.get("assessment", {}).get("overall_assessment")})})

def list_assessments(session_id="", limit=200):
    with engine.begin() as conn:
        rows = conn.execute(text("""
        SELECT a.review_id,a.created_at,a.result_json,h.decision,h.reviewer,h.updated_at
        FROM assessments a LEFT JOIN human_reviews h ON h.review_id=a.review_id AND h.session_id=a.session_id
        WHERE a.session_id=:sid
        ORDER BY a.created_at DESC LIMIT :lim
        """), {"sid": session_id, "lim": limit}).fetchall()
    output = []
    for r in rows:
        result = json.loads(r.result_json)
        output.append({
            "review_id": r.review_id,
            "created_at": str(r.created_at),
            "assessment": result.get("assessment", {}).get("overall_assessment", "UNKNOWN"),
            "validation": result.get("validation", {}).get("status", "UNKNOWN"),
            "human_decision": r.decision or "PENDING",
            "reviewer": r.reviewer or "",
            "last_updated": str(r.updated_at or ""),
        })
    return output

def get_case(review_id, session_id=""):
    with engine.begin() as conn:
        review_row = conn.execute(text("SELECT review_json FROM reviews WHERE review_id=:id AND session_id=:sid"), {"id": review_id, "sid": session_id}).fetchone()
        assessment_row = conn.execute(text("SELECT result_json FROM assessments WHERE review_id=:id AND session_id=:sid"), {"id": review_id, "sid": session_id}).fetchone()
        human_row = conn.execute(text("SELECT * FROM human_reviews WHERE review_id=:id AND session_id=:sid"), {"id": review_id, "sid": session_id}).fetchone()
        audit_rows = conn.execute(text("""
        SELECT event_type,actor,event_json,created_at FROM audit_events
        WHERE review_id=:id AND session_id=:sid ORDER BY id DESC
        """), {"id": review_id, "sid": session_id}).fetchall()
    if not assessment_row:
        return None
    return {
        "review": json.loads(review_row.review_json) if review_row else {},
        "ai_result": json.loads(assessment_row.result_json),
        "human": dict(human_row._mapping) if human_row else {},
        "audit": [{
            "event_type": a.event_type, "actor": a.actor,
            "details": json.loads(a.event_json), "created_at": str(a.created_at)
        } for a in audit_rows]
    }

def save_human_review(review_id, edited_result, report_text, decision, decision_reason, reviewer,
                       review_text=None, organization=None, session_id=""):
    allowed = {"PENDING", "APPROVED_FOR_MANUAL_REVIEW", "REJECTED", "REASSESSMENT_REQUESTED"}
    if decision not in allowed:
        raise ValueError("Unsupported human decision")
    payload = json.dumps(edited_result, ensure_ascii=False)
    # Feed human-approved/corrected outcomes back for future uploads: approving or requesting
    # reassessment both signal "this is the outcome a human stands behind," worth surfacing as a
    # few-shot example on similar future reviews. Rejections are not saved - they only say the AI
    # result was wrong, not what the right answer is.
    if decision in ("APPROVED_FOR_MANUAL_REVIEW", "REASSESSMENT_REQUESTED") and review_text:
        save_feedback(review_id, review_text, organization or "", edited_result.get("classification", {}),
                      edited_result.get("assessment", {}), decision, session_id=session_id)
    event = {
        "decision": decision,
        "decision_reason": decision_reason,
        "edited_result": edited_result,
        "report_text": report_text,
    }
    with engine.begin() as conn:
        conn.execute(text("""
        INSERT INTO human_reviews(session_id, review_id,edited_result_json,report_text,decision,decision_reason,reviewer,updated_at)
        VALUES(:sid,:id,:result,:report,:decision,:reason,:reviewer,CURRENT_TIMESTAMP)
        ON CONFLICT(session_id, review_id) DO UPDATE SET
          edited_result_json=excluded.edited_result_json,
          report_text=excluded.report_text,
          decision=excluded.decision,
          decision_reason=excluded.decision_reason,
          reviewer=excluded.reviewer,
          updated_at=CURRENT_TIMESTAMP
        """), {
            "sid": session_id, "id": review_id, "result": payload, "report": report_text,
            "decision": decision, "reason": decision_reason, "reviewer": reviewer
        })
        conn.execute(text("""
        INSERT INTO audit_events(session_id, review_id,event_type,actor,event_json)
        VALUES(:sid,:id,'HUMAN_REVIEW_SAVED',:actor,:event)
        """), {"sid": session_id, "id": review_id, "actor": reviewer or "unspecified", "event": json.dumps(event, ensure_ascii=False)})

def save_submission_tracking(review_id, submission_status, case_reference, outcome, reviewer, session_id=""):
    allowed = {"NOT_SUBMITTED", "SUBMITTED_MANUALLY", "ACTION_TAKEN", "NO_ACTION", "CLOSED"}
    if submission_status not in allowed:
        raise ValueError("Unsupported submission status")
    event = {"submission_status": submission_status, "case_reference": case_reference, "outcome": outcome}
    with engine.begin() as conn:
        conn.execute(text("""
        UPDATE human_reviews SET submission_status=:status,external_case_reference=:ref,
        external_outcome=:outcome,reviewer=:reviewer,updated_at=CURRENT_TIMESTAMP
        WHERE review_id=:id AND session_id=:sid
        """), {"id": review_id, "sid": session_id, "status": submission_status, "ref": case_reference,
              "outcome": outcome, "reviewer": reviewer,})
        conn.execute(text("""
        INSERT INTO audit_events(session_id, review_id,event_type,actor,event_json)
        VALUES(:sid,:id,'MANUAL_SUBMISSION_TRACKING_UPDATED',:actor,:event)
        """), {"sid": session_id, "id": review_id, "actor": reviewer or "unspecified", "event": json.dumps(event, ensure_ascii=False)})

def save_feedback(review_id, review_text, organization, corrected_classification, corrected_assessment, decision, session_id=""):
    with engine.begin() as conn:
        conn.execute(text("""
        INSERT INTO feedback(session_id, review_id,review_text,organization,corrected_classification_json,corrected_assessment_json,decision)
        VALUES(:sid,:id,:text,:org,:cls,:assess,:decision)
        """), {"sid": session_id, "id": review_id, "text": review_text, "org": organization,
               "cls": json.dumps(corrected_classification, ensure_ascii=False),
               "assess": json.dumps(corrected_assessment, ensure_ascii=False), "decision": decision})

def get_similar_feedback(review_text, organization=None, limit=3, session_id=""):
    """Cheap lexical-overlap similarity over stored feedback, scoped by session and (when given)
    organization. Not a vector search - this is a small, infrequently-queried table, so a simple
    term-overlap score is sufficient and avoids depending on the vector store for this path."""
    from src.policy.retriever import terms
    with engine.begin() as conn:
        if organization:
            rows = conn.execute(text("""
            SELECT review_id,review_text,corrected_classification_json,corrected_assessment_json
            FROM feedback WHERE session_id=:sid AND organization=:org ORDER BY created_at DESC LIMIT 200
            """), {"sid": session_id, "org": organization}).fetchall()
        else:
            rows = conn.execute(text("""
            SELECT review_id,review_text,corrected_classification_json,corrected_assessment_json
            FROM feedback WHERE session_id=:sid ORDER BY created_at DESC LIMIT 200
            """), {"sid": session_id}).fetchall()
    query_terms = set(terms(review_text))
    scored = []
    for r in rows:
        overlap = len(query_terms & set(terms(r.review_text)))
        if overlap > 0:
            scored.append((overlap, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{
        "review_id": r.review_id, "review_text": r.review_text,
        "corrected_classification": json.loads(r.corrected_classification_json),
        "corrected_assessment": json.loads(r.corrected_assessment_json),
    } for _, r in scored[:limit]]

def get_original_ai_result(review_id, session_id=""):
    with engine.begin() as conn:
        row = conn.execute(text("SELECT result_json FROM assessments WHERE review_id=:id AND session_id=:sid"), {"id": review_id, "sid": session_id}).fetchone()
    return json.loads(row.result_json) if row else None
