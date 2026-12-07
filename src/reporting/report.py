def make_review_summary_row(review_id, review_text, result, human=None):
    """One row per review (not per finding) - the "what happened to this upload" view: classification,
    overall assessment, summary, how many policy citations, and whether it's flagged for a human or
    already clear. This is the per-CSV-upload overview; make_finding_rows is the drill-down detail."""
    human = human or {}
    classification = result.get("classification", {})
    assessment = result.get("assessment", {})
    validation = result.get("validation", {})
    findings = assessment.get("findings", [])
    chunk_by_id = {p.get("policy_id", p.get("chunk_id", "")): p for p in result.get("retrieved_policies", [])}
    needs_human_review = validation.get("status") == "NEEDS_HUMAN_REVIEW"

    # Fold each finding's evidence/policy detail into one row per review, so the full chain -
    # input review -> classification -> which exact policy text was matched -> which exact
    # sentence in the review triggered it -> the model's explanation - is visible without
    # cross-referencing a second file. Multiple findings are pipe-joined, aligned by position.
    policy_sections, matched_policy_texts, evidence_excerpts, finding_assessments, explanations = [], [], [], [], []
    for f in findings:
        chunk = chunk_by_id.get(f.get("policy_id"), {})
        source_name = chunk.get("source_name", "")
        section = chunk.get("section", chunk.get("title", ""))
        policy_sections.append(f"{f.get('policy_id','')} ({source_name} — {section})" if source_name else f.get("policy_id", ""))
        matched_policy_texts.append(chunk.get("text", ""))
        evidence_excerpts.append(f.get("review_evidence", ""))
        finding_assessments.append(f.get("assessment", ""))
        explanations.append(f.get("explanation", ""))

    return {
        "review_id": review_id,
        "review_text": review_text,
        "primary_topic": classification.get("primary_topic", ""),
        "topics": ", ".join(classification.get("topics", [])),
        "classification_rationale": classification.get("rationale", ""),
        "overall_assessment": assessment.get("overall_assessment", ""),
        "summary": assessment.get("summary", ""),
        "findings_count": len(findings),
        "policy_ids_and_sections_cited": " | ".join(policy_sections),
        "matched_policy_text": " | ".join(matched_policy_texts),
        "review_evidence": " | ".join(evidence_excerpts),
        "finding_assessments": " | ".join(finding_assessments),
        "finding_explanations": " | ".join(explanations),
        "validation_status": validation.get("status", ""),
        "needs_human_review": needs_human_review,
        # PASS means the deterministic checks (evidence/policy-id/label consistency) found no
        # problem with the AI's own output - it does NOT mean the content is free of a policy
        # issue. A human still makes the final call either way; this only flags which cases have
        # an extra, concrete reason (a failed check) to look at first.
        "status_label": "FLAGGED — FAILED AUTOMATED CONSISTENCY CHECK" if needs_human_review else "PASSED AUTOMATED CONSISTENCY CHECK",
        "human_decision": human.get("decision", "PENDING"),
        "reviewer": human.get("reviewer", ""),
    }


def make_finding_rows(review_id, review_text, result):
    """One row per finding, joining the policy_id to the actual retrieved chunk text and the
    exact review evidence, so a human reviewer (or a downloaded CSV) can see why a given policy
    was tagged to this review without cross-referencing separate JSON blobs by hand."""
    assessment = result.get("assessment", {})
    validation = result.get("validation", {})
    chunk_by_id = {p.get("policy_id", p.get("chunk_id", "")): p for p in result.get("retrieved_policies", [])}
    findings = assessment.get("findings", [])
    rows = []
    base = {
        "review_id": review_id,
        "review_text": review_text,
        "overall_assessment": assessment.get("overall_assessment", ""),
        "validation_status": validation.get("status", ""),
        "validation_errors": " | ".join(validation.get("errors", [])),
    }
    if not findings:
        rows.append({**base, "policy_id": "", "policy_source_name": "", "policy_section": "",
                     "matched_policy_text": "", "review_evidence": "", "finding_assessment": "",
                     "explanation": "No findings produced."})
        return rows
    for f in findings:
        chunk = chunk_by_id.get(f.get("policy_id"), {})
        rows.append({
            **base,
            "policy_id": f.get("policy_id", ""),
            "policy_source_name": chunk.get("source_name", ""),
            "policy_section": chunk.get("section", chunk.get("title", "")),
            "matched_policy_text": chunk.get("text", ""),
            "review_evidence": f.get("review_evidence", ""),
            "finding_assessment": f.get("assessment", ""),
            "explanation": f.get("explanation", ""),
        })
    return rows


def make_report(result):
    assessment = result.get("assessment", {})
    lines = [f"Review ID: {result.get('review_id', '')}", f"Mode: {result.get('mode', '')}",
             f"Overall assessment: {assessment.get('overall_assessment', 'UNKNOWN')}",
             f"Validation: {result.get('validation', {}).get('status', 'UNKNOWN')}", "", "Summary:",
             assessment.get("summary", ""), "", "Findings:"]
    for f in assessment.get("findings", []):
        lines.extend([f"- Policy ID: {f.get('policy_id')}", f"  Topic: {f.get('topic')}",
                      f"  Assessment: {f.get('assessment')}", f"  Evidence: {f.get('review_evidence')}",
                      f"  Explanation: {f.get('explanation')}"])
    lines += ["", "Retrieved policy sources:"]
    for p in result.get("retrieved_policies", []):
        lines.append(f"- {p.get('policy_id', p.get('chunk_id', ''))} | {p.get('title', p.get('source_name', ''))} | {p.get('source_url', '')} | version={p.get('version', '')}")
    lines += ["", "Human review required. This is not a decision by the source owner or authority, and no outcome is guaranteed."]
    return "\n".join(lines)
