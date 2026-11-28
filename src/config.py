"""Shared settings for training, serving and monitoring."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "Fraudulent_E-Commerce_Transaction_Data.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
LOG_DIR = ROOT / "logs"

RANDOM_STATE = 42
TARGET = "is_fraud"
MODEL_VERSION = "1.0.0"

# raw Kaggle column -> name used in the code
RAW_COLUMNS = {
    "Transaction ID": "transaction_id",
    "Customer ID": "customer_id",
    "Transaction Amount": "amount",
    "Transaction Date": "transaction_date",
    "Payment Method": "payment_method",
    "Product Category": "product_category",
    "Quantity": "quantity",
    "Customer Age": "customer_age",
    "Customer Location": "customer_location",
    "Device Used": "device",
    "IP Address": "ip_address",
    "Shipping Address": "shipping_address",
    "Billing Address": "billing_address",
    "Is Fraudulent": "is_fraud",
    "Account Age Days": "account_age_days",
    "Transaction Hour": "transaction_hour",
}

# columns that are never given to a model (see the leakage audit in data_pipeline.py)
EXCLUDED_COLUMNS = {
    "transaction_id": "unique per row, identifier only",
    "customer_id": "unique per row, identifier only",
    "ip_address": "identifier, about one value per row",
    "customer_location": "about 99,000 distinct values, no stable signal",
    "transaction_hour": "generation artefact: disagrees with the hour in transaction_date only for fraud rows",
}

CAT_COLS = ["payment_method", "product_category", "device"]

# the inputs the API accepts (raw transaction fields, before feature building)
INPUT_COLUMNS = ["transaction_id", "amount", "quantity", "customer_age", "account_age_days",
                 "payment_method", "product_category", "device", "transaction_date",
                 "shipping_address", "billing_address"]

# features the final model uses (chosen in the Apex-2 notebook with mutual information)
SELECTED_FEATURES = ["log_amount", "log_unit_price", "account_age_days", "is_new_account"]

# tuned HistGradientBoosting settings from the Apex-2 notebook (3-fold CV, average precision)
HGB_PARAMS = dict(learning_rate=0.065, max_leaf_nodes=15, min_samples_leaf=50,
                  l2_regularization=10.0, max_iter=200, max_depth=10)

NEW_ACCOUNT_DAYS = 30
REVIEW_COST = 5.0          # assumed cost of reviewing one flagged transaction (dollars)
REVIEW_BUDGET = 0.05       # share of transactions a review team can check (top-k view)
