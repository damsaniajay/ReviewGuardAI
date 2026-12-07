OVERALL_ASSESSMENT_LABELS = {"POTENTIAL_VIOLATION", "LEGITIMATE_PRODUCT_FEEDBACK", "MIXED_REQUIRES_REVIEW", "INSUFFICIENT_EVIDENCE"}
FINDING_ASSESSMENT_LABELS = {"POTENTIAL_VIOLATION", "NO_ISSUE", "UNCERTAIN"}

def validate_assessment(review_text, assessment, policy_chunks):
    known = {p["policy_id"] for p in policy_chunks}
    errors = []
    overall = assessment.get("overall_assessment")
    if overall not in OVERALL_ASSESSMENT_LABELS:
        errors.append(f"overall_assessment '{overall}' is not one of the allowed labels.")
    for finding in assessment.get("findings", []):
        if finding.get("policy_id") not in known:
            errors.append("Finding references a policy ID not present in retrieved policy context.")
        evidence = finding.get("review_evidence", "")
        if evidence and evidence not in review_text:
            errors.append("Finding evidence excerpt is not an exact substring of the original review.")
        if finding.get("assessment") not in FINDING_ASSESSMENT_LABELS:
            errors.append(f"Finding assessment '{finding.get('assessment')}' is not one of the allowed labels.")

    # Structural consistency checks: MIXED_REQUIRES_REVIEW should reflect genuine tension between
    # multiple facets of the content, not a single finding or a clean sweep of NO_ISSUE findings.
    # These checks are generic (based on finding count/labels only), not tied to any specific policy wording.
    findings = assessment.get("findings", [])
    if overall == "MIXED_REQUIRES_REVIEW":
        if len(findings) < 2:
            errors.append("overall_assessment is MIXED_REQUIRES_REVIEW but fewer than two findings were produced; inconsistent with 'mixed' content.")
        elif findings and all(f.get("assessment") == "NO_ISSUE" for f in findings):
            errors.append("overall_assessment is MIXED_REQUIRES_REVIEW but every finding is NO_ISSUE; label is inconsistent with the findings.")

    return {"status": "PASS" if not errors else "NEEDS_HUMAN_REVIEW", "errors": errors,
            "policy_references_valid": not any("policy ID" in e for e in errors),
            "evidence_verified": not any("evidence excerpt" in e for e in errors),
            "labels_valid": not any("allowed labels" in e for e in errors),
            "label_consistent": not any("inconsistent" in e for e in errors)}
