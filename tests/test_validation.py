from src.validation import validate_assessment

def test_valid_evidence_and_policy_id():
    result = validate_assessment(
        "The seller was rude.",
        {"overall_assessment": "POTENTIAL_VIOLATION",
         "findings": [{"policy_id": "P-1", "review_evidence": "seller was rude.", "assessment": "POTENTIAL_VIOLATION"}]},
        [{"policy_id": "P-1"}])
    assert result["status"] == "PASS"

def test_unknown_policy_id_fails():
    result = validate_assessment(
        "abc",
        {"overall_assessment": "POTENTIAL_VIOLATION",
         "findings": [{"policy_id": "BAD", "review_evidence": "abc", "assessment": "POTENTIAL_VIOLATION"}]},
        [{"policy_id": "P1"}])
    assert result["status"] == "NEEDS_HUMAN_REVIEW"

def test_invalid_overall_assessment_label_fails():
    result = validate_assessment(
        "abc",
        {"overall_assessment": "COMPLIANT", "findings": []},
        [{"policy_id": "P1"}])
    assert result["status"] == "NEEDS_HUMAN_REVIEW"
    assert result["labels_valid"] is False

def test_invalid_finding_assessment_label_fails():
    result = validate_assessment(
        "abc",
        {"overall_assessment": "POTENTIAL_VIOLATION",
         "findings": [{"policy_id": "P1", "review_evidence": "abc", "assessment": "COMPLIANT"}]},
        [{"policy_id": "P1"}])
    assert result["status"] == "NEEDS_HUMAN_REVIEW"
    assert result["labels_valid"] is False
