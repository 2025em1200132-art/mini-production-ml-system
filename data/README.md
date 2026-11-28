The dataset is not committed (393 MB, over GitHub's 100 MB file limit). Fetch it with:

```bash
pip install kagglehub
python scripts/fetch_data.py
```

This downloads the Kaggle dataset and copies the large file
`Fraudulent_E-Commerce_Transaction_Data.csv` (1,472,952 rows) into this folder.

Manual alternative: download the zip from
https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions
and unzip the large CSV (not the one ending in `_2`) into this folder.

Then `python -m src.data_pipeline` writes the train / validation / test splits to `data/processed/`.

The API (`python -m serving.app`), the tests and `scripts/robustness_check.py` do not need the data.
