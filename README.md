# Product Review Sentiment Analysis

A Streamlit app that classifies product reviews as positive, neutral, or negative using a fitted TF-IDF and Logistic Regression model. The app includes a review analyzer, dataset explorer, and model evaluation details.

## Run locally

Requires Python 3.12.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that can access this repository.
2. Select **Create app**, then choose `Kubra-AIML/Product_review_sentiment_analysis`, branch `main`, and entrypoint `app.py`.
3. In **Advanced settings**, select Python 3.12, then deploy.

The root `requirements.txt` contains the deployment dependencies. The saved model and processed dataset are included in the repository. Review the app's visibility settings before sharing its URL.