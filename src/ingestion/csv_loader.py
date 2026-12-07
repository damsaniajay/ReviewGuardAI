import re
import pandas as pd
from src.schemas import Review
REQUIRED = {"review_id", "review_text", "rating"}

def clean(value):
    value = re.sub(r"<[^>]*>", " ", str(value or "").strip())
    return re.sub(r"\s+", " ", value).strip()

def load_reviews(df: pd.DataFrame):
    missing = REQUIRED - set(df.columns)
    if missing:
        return [], [{"row": "-", "error": f"Missing required columns: {', '.join(sorted(missing))}"}]
    reviews, errors, seen = [], [], set()
    for idx, row in df.iterrows():
        try:
            rid = clean(row["review_id"])
            if not rid: raise ValueError("review_id is required")
            if rid in seen: raise ValueError("Duplicate review_id in this upload")
            seen.add(rid)
            text = clean(row["review_text"])
            if not text: raise ValueError("review_text is required")
            rating = int(float(row["rating"]))
            vp = clean(row.get("verified_purchase", ""))
            verified = (vp.lower() in {"true", "1", "yes", "y"}) if vp else None
            source_platform = clean(row.get("source_platform", row.get("marketplace", "UNSPECIFIED"))) or "UNSPECIFIED"
            reviews.append(Review(
                review_id=rid, product_id=clean(row.get("product_id", "")), product_title=clean(row.get("product_title", "")),
                review_text=text, rating=rating, marketplace=source_platform,
                jurisdiction=clean(row.get("jurisdiction", "")) or None,
                source_organization=clean(row.get("source_organization", "")) or None,
                review_title=clean(row.get("review_title", "")) or None,
                review_date=clean(row.get("review_date", "")) or None,
                review_url=clean(row.get("review_url", "")) or None, verified_purchase=verified))
        except Exception as exc:
            errors.append({"row": int(idx) + 2, "error": str(exc)})
    return reviews, errors
