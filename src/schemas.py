from typing import Literal
from pydantic import BaseModel, Field

class Review(BaseModel):
    review_id: str
    product_id: str = ""
    product_title: str = ""
    review_text: str
    rating: int = Field(ge=1, le=5)
    marketplace: str = "UNSPECIFIED"  # legacy field used to retain source platform/context
    jurisdiction: str | None = None
    source_organization: str | None = None
    review_title: str | None = None
    review_date: str | None = None
    review_url: str | None = None
    verified_purchase: bool | None = None

class Classification(BaseModel):
    primary_topic: str
    topics: list[str]
    rationale: str

class PolicyFinding(BaseModel):
    policy_id: str
    topic: str
    review_evidence: str
    assessment: Literal["POTENTIAL_VIOLATION", "NO_ISSUE", "UNCERTAIN"]
    explanation: str

class Assessment(BaseModel):
    overall_assessment: Literal["POTENTIAL_VIOLATION", "LEGITIMATE_PRODUCT_FEEDBACK", "MIXED_REQUIRES_REVIEW", "INSUFFICIENT_EVIDENCE"]
    findings: list[PolicyFinding]
    summary: str
