"""Evaluation harness for retrieval and assessment quality.

Uses the project's own synthetic ground-truth files under
data/reference_inputs/evaluation/. These are explicitly marked as
illustrative smoke-test fixtures, not statistically valid benchmarks -
results here indicate directional health, not production accuracy.

Run directly: python -m src.evaluation.run_eval [--repeats N]
"""
import argparse
import json
from pathlib import Path

from src.policy.retriever import retrieve
from src.orchestration.pipeline import ReviewPipeline
from src.schemas import Review

EVAL_DIR = Path("data/reference_inputs/evaluation")


def evaluate_retrieval(top_k=5):
    data = json.loads((EVAL_DIR / "retrieval_ground_truth.json").read_text())
    rows = []
    for q in data["queries"]:
        results = retrieve(q["query"], top_k=top_k)
        sources_hit = [r.get("metadata", {}).get("source_name", "") for r in results]
        sections_hit = [r.get("metadata", {}).get("section", "") for r in results]

        source_recall = any(q["expected_source"] in s for s in sources_hit)

        section_hits = []
        rank_of_first_hit = None
        for i, (src, sec) in enumerate(zip(sources_hit, sections_hit), start=1):
            if q["expected_source"] in src and any(exp.lower() in sec.lower() for exp in q["expected_sections"]):
                section_hits.append(sec)
                if rank_of_first_hit is None:
                    rank_of_first_hit = i

        expected_section_recall = len(set(_matched_sections(sections_hit, sources_hit, q))) / max(len(q["expected_sections"]), 1)
        mrr = (1.0 / rank_of_first_hit) if rank_of_first_hit else 0.0

        rows.append({
            "query_id": q["query_id"], "query": q["query"][:80] + "...",
            "expected_source": q["expected_source"], "expected_sections": q["expected_sections"],
            "retrieved_count": len(results),
            "source_recall_hit": source_recall,
            "expected_section_recall": round(expected_section_recall, 2),
            "reciprocal_rank": round(mrr, 3),
            "top_sections_retrieved": sections_hit[:top_k],
        })

    n = len(rows)
    summary = {
        "num_queries": n,
        "abstention_rate": round(sum(1 for r in rows if r["retrieved_count"] == 0) / n, 3) if n else 0,
        "source_recall_at_k": round(sum(1 for r in rows if r["source_recall_hit"]) / n, 3) if n else 0,
        "mean_expected_section_recall": round(sum(r["expected_section_recall"] for r in rows) / n, 3) if n else 0,
        "mrr": round(sum(r["reciprocal_rank"] for r in rows) / n, 3) if n else 0,
    }
    return {"summary": summary, "rows": rows}


def _matched_sections(sections_hit, sources_hit, q):
    matched = []
    for exp in q["expected_sections"]:
        for src, sec in zip(sources_hit, sections_hit):
            if q["expected_source"] in src and exp.lower() in sec.lower():
                matched.append(exp)
                break
    return matched


def evaluate_assessment(mode="gemini", repeats=1, organization=None, jurisdiction=None):
    data = json.loads((EVAL_DIR / "assessment_smoke_cases.json").read_text())
    pipeline = ReviewPipeline(mode)
    rows = []
    for case in data["cases"]:
        outcomes = []
        for attempt in range(repeats):
            review = Review(review_id=f"{case['case_id']}-{attempt}", product_id="EVAL", product_title="Evaluation case",
                             review_text=case["input"], rating=3, source_platform="Evaluation harness",
                             source_organization=organization, jurisdiction=jurisdiction)
            result = pipeline.run(review)
            outcomes.append({
                "overall_assessment": result["assessment"].get("overall_assessment"),
                "validation_status": result["validation"]["status"],
                "validation_errors": result["validation"]["errors"],
            })
        observed = [o["overall_assessment"] for o in outcomes]
        unique = sorted(set(observed))
        matched_expected = case["expected"] in observed
        rows.append({
            "case_id": case["case_id"], "input": case["input"], "expected": case["expected"],
            "observed_labels": observed, "unique_labels_seen": unique,
            "matched_expected_at_least_once": matched_expected,
            "fully_consistent_across_repeats": len(unique) == 1,
            "any_needed_human_review": any(o["validation_status"] == "NEEDS_HUMAN_REVIEW" for o in outcomes),
            "reason": case.get("reason", ""),
        })

    n = len(rows)
    summary = {
        "num_cases": n, "repeats_per_case": repeats,
        "exact_match_rate": round(sum(1 for r in rows if r["matched_expected_at_least_once"]) / n, 3) if n else 0,
        "fully_consistent_rate": round(sum(1 for r in rows if r["fully_consistent_across_repeats"]) / n, 3) if n else 0,
        "human_review_rate": round(sum(1 for r in rows if r["any_needed_human_review"]) / n, 3) if n else 0,
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1, help="Times to re-run each assessment case to measure consistency")
    parser.add_argument("--mode", default="gemini")
    parser.add_argument("--organization", default=None)
    parser.add_argument("--jurisdiction", default=None)
    parser.add_argument("--skip-assessment", action="store_true")
    args = parser.parse_args()

    print("=" * 80)
    print("RETRIEVAL EVALUATION (data/reference_inputs/evaluation/retrieval_ground_truth.json)")
    retrieval_result = evaluate_retrieval()
    print(json.dumps(retrieval_result["summary"], indent=2))
    for row in retrieval_result["rows"]:
        print("-", row["query_id"], "| source_hit:", row["source_recall_hit"],
              "| section_recall:", row["expected_section_recall"], "| RR:", row["reciprocal_rank"])

    if not args.skip_assessment:
        print("=" * 80)
        print(f"ASSESSMENT EVALUATION (data/reference_inputs/evaluation/assessment_smoke_cases.json), repeats={args.repeats}")
        assessment_result = evaluate_assessment(mode=args.mode, repeats=args.repeats,
                                                  organization=args.organization, jurisdiction=args.jurisdiction)
        print(json.dumps(assessment_result["summary"], indent=2))
        for row in assessment_result["rows"]:
            print("-", row["case_id"], "| expected:", row["expected"], "| observed:", row["observed_labels"],
                  "| consistent:", row["fully_consistent_across_repeats"])
