# 🏨 Hotel Cancellation Risk Manager

Predicts, **at the moment a booking is made**, how likely it is to be cancelled, so a hotel can send a reminder, ask for confirmation or offer a better deal.
**Decision support only – the hotel manager makes the final decision.**

* Task: binary classification (`is_canceled`) · Model: tuned **XGBoost** (compared with Logistic Regression and Random Forest)
* Time-based evaluation: train on arrivals Jul 2015 – Dec 2016, **test on Jan – Aug 2017** (ROC-AUC 0.821, PR-AUC 0.780)
* Explainability: SHAP (global + per-booking) and permutation importance
* App: Streamlit – risk form, gauge, "why?" chart, recommended actions, dashboard, batch CSV scoring

## Folder layout
| Path | What it is |
|---|---|
| `Hotel_Cancellation_ML_Project.ipynb` | Full workflow with outputs: problem → data audit → cleaning → EDA → features → 3 models → evaluation → XAI → save |
| `hotel_ml.py` | Shared cleaning / feature / validation code used by **both** the notebook and the app (same schema) |
| `app.py` | Streamlit application |
| `models/hotel_cancellation_model.joblib` | Fitted pipeline (preprocessing + model) + calibrator + metadata |
| `assets/` | Dashboard statistics, result tables, `results.json` |
| `figures/` | All charts produced by the notebook |
| `data/hotel_bookings.csv` | Kaggle *Hotel Booking Demand* (see provenance) |
| `requirements.txt` | Pinned packages for the app · `requirements-notebook.txt` adds notebook-only packages |

## Run locally (reproducible launch guide)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                   # opens http://localhost:8501
```
To re-train everything: `pip install -r requirements-notebook.txt`, then run all cells of the notebook (≈ 10–15 min on 2 CPU cores).

## Deploy to a public link (Streamlit Community Cloud, free)
1. Create a **GitHub** repository and upload the contents of this folder (the CSV is 17 MB – fine for GitHub).
2. Go to **share.streamlit.io**, sign in with GitHub, click **Create app / New app**.
3. Pick the repository and branch, set **Main file path = `app.py`**.
4. Under *Advanced settings* choose **Python 3.12 or 3.13** (the pinned `requirements.txt` was tested on 3.13).
5. Press **Deploy**. After a few minutes you get a public URL like `https://<your-app-name>.streamlit.app` – put it in the report.

If the build complains about a package version, the quickest fix is to use the same Python version as above; the model file was saved with the exact versions in `requirements.txt`.

## 2-minute demo script (for the short demo video)
1. *Problem (15 s):* "Late cancellations cost hotels revenue; we score each booking the moment it is made."
2. *Form (20 s):* defaults = City Hotel, Online TA, 90 days, no deposit → show the **tier, gauge and recommended action**.
3. *Why (25 s):* point at the SHAP bar chart and the "Main reasons" sentence. Change **lead time to 300** and **special requests to 2** → press *Assess risk* → show how the bars move.
4. *Deposit caveat (15 s):* choose **Non Refund** → ~99 % risk + warning that this is a data artefact.
5. *Bad input (10 s):* set adults = 0 → friendly error message, no crash.
6. *Dashboard (15 s):* cancellation rate by month / hotel / deposit / lead time, model metrics.
7. *Batch (10 s):* download the template, upload it, download scored file.
8. *Limits (10 s):* "decision support, not auto-cancel; trained on two Portuguese hotels, 2015-2017."

## Dataset provenance & licence
*Hotel Booking Demand* – Nuno Antonio, Ana de Almeida, Luis Nunes (2019), **Data in Brief 22:41-49**, doi:10.1016/j.dib.2018.11.126. Real bookings of a resort hotel (H1, Algarve) and a city hotel (H2, Lisbon), arrivals 1 Jul 2015 – 31 Aug 2017; identifiers removed by the authors.
Open access under **CC BY 4.0** (attribution required). Kaggle copy: `hotel_bookings.csv`.

## What the app cannot do
It does not cancel or reject bookings, it is not trained on your own hotel, it ignores nationality/agent/ID information on purpose, and SHAP explains the model, not real-world causes.
