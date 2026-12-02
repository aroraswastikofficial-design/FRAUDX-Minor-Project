# FRAUDX Lite — Credit Card Fraud Detection Demo

Simplified, deploy-anywhere version of the FRAUDX minor project: synthetic-fraud
augmentation of the **training set only**, three models, honest evaluation on
**real transactions only**, and a single-transaction scoring page.

No TensorFlow, no Kaggle account, no dataset download: the app ships with a
built-in simulated dataset (same schema as the project data) and also accepts
your own CSV.

## Run locally (2 minutes)

    pip install -r requirements.txt
    streamlit run app.py          # opens http://localhost:8501

Run the tests:  `python -m pytest -q`  (8 tests)

## Deploy

**Streamlit Community Cloud (free, easiest):** push this folder to a GitHub repo,
go to share.streamlit.io, choose the repo and set the main file to `app.py`.

**Docker:**

    docker build -t fraudx-lite .
    docker run -p 8501:8501 fraudx-lite

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI: data, augmentation, results, score a transaction |
| `core.py` | Demo data, leakage-free preprocessing pipeline, augmentation, models, metrics |
| `tests/test_core.py` | 8 unit tests (schema, adults only, no leakage, unseen categories, augmentation, test set real-only, scoring) |

## Demo script (5 minutes)

1. **Data tab** — fraud is ~2 %, so a model that never flags fraud is ~98 % accurate. Accuracy is misleading.
2. Method = *None*, press **Run** — baseline fraud precision / recall / F1.
3. Method = *Fast jitter oversampling* (target 40 %), **Run** — fraud recall rises for every model.
   Note the precision drop: more alerts. The test set holds real transactions only, so this
   trade-off is the honest one (the report's 0.99+ scores come from a test set that contained synthetic fraud).
4. **Score a transaction** — try amount 950, category `shopping_net`, hour 2 (night) vs amount 20, `grocery_pos`, hour 14.

## Notes

* Augmentation options: *Fast jitter* (default, no extra libraries) and *CTGAN*
  (`pip install sdv`; slower; one global CTGAN on training fraud, not card-wise as in the full report).
* Demo data is simulated, so results illustrate the method and do not reproduce the report's numbers.
* To use the real Kaggle CSV, upload it in the sidebar (needs the 12 columns shown in the app).
