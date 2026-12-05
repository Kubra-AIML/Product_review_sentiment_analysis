

import csv
import json
from collections import Counter

import joblib
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    PROCESSED_DATA_PATH,
    ARTIFACT_DIR,
    REPORT_DIR,
    MODEL_PATH,
    METADATA_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    MAX_FEATURES,
    NGRAM_RANGE,
    MIN_DF,
    MAX_DF
)

def main():

    # Check dataset
    if not PROCESSED_DATA_PATH.exists():

        raise FileNotFoundError(
            f"Preprocessed dataset not found: {PROCESSED_DATA_PATH}\n"
            "Run src/preprocess_dataset_stdlib.py first."
        )

    # Create output folders
    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load the preprocessed dataset without importing pandas
    print("\nLoading preprocessed dataset...")

    with PROCESSED_DATA_PATH.open(encoding="utf-8", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        required_columns = {"text", "sentiment"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Preprocessed dataset must contain text and sentiment columns."
            )

        records = [
            row for row in reader
            if row.get("text", "").strip() and row.get("sentiment", "").strip()
        ]

    X = [row["text"] for row in records]
    y = [row["sentiment"] for row in records]
    class_counts = Counter(y)

    if not records:
        raise ValueError("The preprocessed dataset contains no usable records.")

    print("\nUsable reviews:", len(records))
    print("\nClass distribution:", dict(class_counts))

    # Ensure every class can be represented in both splits
    if min(class_counts.values()) < 2:
        raise ValueError(
            "Each sentiment class needs at least "
            "two samples for stratified splitting."
        )

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Create machine learning pipeline
    pipeline = Pipeline([

        (
            "tfidf",

            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=NGRAM_RANGE,
                max_features=MAX_FEATURES,
                min_df=MIN_DF,
                max_df=MAX_DF,
                sublinear_tf=True
            )
        ),

        (
            "classifier",

            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    # Train model
    print("\nTraining model...")

    pipeline.fit(
        X_train,
        y_train
    )

    print("Model training completed!")

    # Predictions
    predictions = pipeline.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\nModel Accuracy:", round(accuracy, 4))

    # Classification report
    labels = [
        "negative",
        "neutral",
        "positive"
    ]

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Save classification report
    CLASSIFICATION_REPORT_PATH.write_text(
        f"Test Accuracy: {accuracy:.4f}\n\n{report}",
        encoding="utf-8"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    figure, axis = plt.subplots(figsize=(7, 5))
    heatmap = axis.imshow(cm, interpolation="nearest", cmap="Blues")
    figure.colorbar(heatmap, ax=axis)
    axis.set_xticks(range(len(labels)), labels=labels)
    axis.set_yticks(range(len(labels)), labels=labels)

    threshold = cm.max() / 2
    for row_index in range(cm.shape[0]):
        for column_index in range(cm.shape[1]):
            value = cm[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:d}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black"
            )

    axis.set_xlabel("Predicted Sentiment")
    axis.set_ylabel("Actual Sentiment")
    axis.set_title("Sentiment Analysis Confusion Matrix")
    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH, dpi=160)
    plt.close(figure)

    # Save trained model
    joblib.dump(
        pipeline,
        MODEL_PATH
    )

    # Save metadata
    metadata = {

        "model_name": "TF-IDF + Logistic Regression",

        "dataset_file": PROCESSED_DATA_PATH.name,

        "usable_records": len(records),

        "training_records": int(len(X_train)),

        "testing_records": int(len(X_test)),

        "test_accuracy": float(accuracy),

        "sentiment_labels": labels,

        "rating_mapping": {
            "1-2": "negative",
            "3": "neutral",
            "4-5": "positive"
        },

        "random_state": RANDOM_STATE,

        "test_size": TEST_SIZE
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nModel saved successfully!")

    print("Model location:", MODEL_PATH)

    print("Metadata location:", METADATA_PATH)

    print("Report location:", CLASSIFICATION_REPORT_PATH)

    print("Confusion matrix:", CONFUSION_MATRIX_PATH)

    print("\nAll training operations completed!")


if __name__ == "__main__":
    main()
