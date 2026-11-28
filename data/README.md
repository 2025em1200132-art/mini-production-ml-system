Put `Fraudulent_E-Commerce_Transaction_Data.csv` here (the large file, 1,472,952 rows).

Source: https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions

With a Kaggle account you can also fetch it in Python:

```python
import kagglehub, shutil, pathlib
path = pathlib.Path(kagglehub.dataset_download("shriyashjagtap/fraudulent-e-commerce-transactions"))
shutil.copy(path / "Fraudulent_E-Commerce_Transaction_Data.csv", "data/")
```

`python -m src.data_pipeline` writes the train / validation / test splits to `data/processed/`.
