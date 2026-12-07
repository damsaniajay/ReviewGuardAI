import pandas as pd
from src.ingestion.csv_loader import load_reviews

def test_load_valid_review():
    df = pd.DataFrame([{"review_id":"1","product_id":"p1","product_title":"Item","review_text":"Works well","rating":"5","marketplace":"US"}])
    reviews, errors = load_reviews(df)
    assert len(reviews) == 1 and not errors and reviews[0].rating == 5

def test_reject_rating_out_of_range():
    df = pd.DataFrame([{"review_id":"1","product_id":"p1","product_title":"Item","review_text":"Works well","rating":"8","marketplace":"US"}])
    reviews, errors = load_reviews(df)
    assert not reviews and errors


def test_accepts_source_agnostic_review_csv():
    df = pd.DataFrame([{"review_id":"generic-1", "review_text":"The service was helpful", "rating":"4", "source_platform":"Provider X"}])
    reviews, errors = load_reviews(df)
    assert not errors and len(reviews) == 1
    assert reviews[0].marketplace == "Provider X"
    assert reviews[0].product_id == ""
