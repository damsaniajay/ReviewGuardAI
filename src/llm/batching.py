def index_batch_response(response, requested_ids):
    """Map a {"items": [...]} batch response back to a dict keyed by review_id, and verify every
    requested id came back exactly once. Raises if the model dropped, duplicated, or invented an id -
    callers should treat that as a signal to fall back to per-item calls rather than guess."""
    items = response.get("items") if isinstance(response, dict) else None
    if not isinstance(items, list):
        raise ValueError("Batch response missing an 'items' array.")
    by_id = {}
    for item in items:
        rid = item.get("review_id")
        if rid in by_id:
            raise ValueError(f"Batch response contains duplicate review_id: {rid!r}")
        by_id[rid] = item
    requested = set(requested_ids)
    returned = set(by_id)
    if returned != requested:
        missing = requested - returned
        extra = returned - requested
        raise ValueError(f"Batch response id mismatch - missing: {missing}, unexpected: {extra}")
    return by_id
