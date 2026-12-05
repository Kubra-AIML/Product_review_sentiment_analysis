
from pathlib import Path

# Main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset path
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Dataset-SA.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "reviews_preprocessed.csv"
)

# Output directories
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"

# Model output files
MODEL_PATH = ARTIFACT_DIR / "sentiment_pipeline.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

# Evaluation output files
CLASSIFICATION_REPORT_PATH = (
    REPORT_DIR / "classification_report.txt"
)
CONFUSION_MATRIX_PATH = (
    REPORT_DIR / "confusion_matrix.png"
)

# Machine learning configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20

# TF-IDF configuration
MAX_FEATURES = 50000
NGRAM_RANGE = (1, 2)
MIN_DF = 2
MAX_DF = 0.95
