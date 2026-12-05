import csv
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "Dataset-SA.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "reviews_preprocessed.csv"

COLUMN_ALIASES = {
    "product": {"product name", "product", "productname"},
    "rating": {"rate", "rating", "ratings", "customer rating"},
    "review": {"review", "reviews", "review text", "review body"},
    "summary": {"summary", "review summary", "review title"},
}


def normalize_column_name(name):
    return re.sub(r"[^a-z0-9]+", " ", name.strip().lower()).strip()


def find_column(columns, aliases):
    normalized = {normalize_column_name(column): column for column in columns}
    for alias in aliases:
        column = normalized.get(normalize_column_name(alias))
        if column is not None:
            return column
    return None


def clean_value(value):
    return value or ""


def preprocess():
    with INPUT_PATH.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("The CSV file is empty or has no header.")

        product_column = find_column(reader.fieldnames, COLUMN_ALIASES["product"])
        rating_column = find_column(reader.fieldnames, COLUMN_ALIASES["rating"])
        review_column = find_column(reader.fieldnames, COLUMN_ALIASES["review"])
        summary_column = find_column(reader.fieldnames, COLUMN_ALIASES["summary"])

        if rating_column is None:
            raise ValueError(f"Rating column not found: {reader.fieldnames}")
        if review_column is None and summary_column is None:
            raise ValueError("Neither review nor summary column was found.")

        records = []
        seen = set()
        for row in reader:
            rating_match = re.search(r"([0-9]+(?:\.[0-9]+)?)", clean_value(row.get(rating_column)))
            if rating_match is None:
                continue

            rating = float(rating_match.group(1))
            if not 1 <= rating <= 5:
                continue

            summary = clean_value(row.get(summary_column)) if summary_column else ""
            review = clean_value(row.get(review_column)) if review_column else ""
            text = re.sub(r"\s+", " ", f"{summary.strip()} {review.strip()}").strip()
            if not text:
                continue

            sentiment = "negative" if rating <= 2 else "neutral" if rating == 3 else "positive"
            if (text, sentiment) in seen:
                continue
            seen.add((text, sentiment))

            records.append({
                "product_name": clean_value(row.get(product_column)) if product_column else "",
                "text": text,
                "rating": rating,
                "sentiment": sentiment,
            })

    if not records:
        raise ValueError("No valid review records remained after preprocessing.")
    if len({record["sentiment"] for record in records}) < 2:
        raise ValueError("At least two sentiment classes are required.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["product_name", "text", "rating", "sentiment"])
        writer.writeheader()
        writer.writerows(records)

    distribution = Counter(record["sentiment"] for record in records)
    print(f"Preprocessed rows: {len(records)}")
    print(f"Sentiment distribution: {dict(distribution)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    preprocess()