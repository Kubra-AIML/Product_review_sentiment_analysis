
import argparse
import json
import joblib

from src.config import MODEL_PATH


def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model not found. "
            "Run python -m src.train first."
        )

    return joblib.load(MODEL_PATH)


def predict_sentiment(review_text, model=None):

    if (
        not isinstance(review_text, str)
        or not review_text.strip()
    ):

        raise ValueError(
            "Please provide a valid customer review."
        )

    if model is None:
        model = load_model()

    # Predict sentiment
    prediction = model.predict(
        [review_text.strip()]
    )[0]

    # Get class probabilities
    probabilities = model.predict_proba(
        [review_text.strip()]
    )[0]

    classes = model.named_steps[
        "classifier"
    ].classes_

    scores = {

        str(label): round(float(score), 4)

        for label, score in zip(
            classes,
            probabilities
        )
    }

    return {

        "sentiment": str(prediction),

        "probabilities": scores

    }


def main():

    parser = argparse.ArgumentParser(
        description="Product Review Sentiment Prediction"
    )

    parser.add_argument(
        "review",
        nargs="+",
        help="Enter customer review"
    )

    args = parser.parse_args()

    review_text = " ".join(args.review)

    result = predict_sentiment(review_text)

    print("\nPrediction Result:")

    print(
        json.dumps(
            result,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
