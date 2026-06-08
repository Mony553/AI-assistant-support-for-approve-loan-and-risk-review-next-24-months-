# Guarantee Loan Portfolio Review

This repository is an internal guarantee review decision-support project for guarantee portfolios.

The system supports human guarantee review. Its main purpose is to prioritize guarantee cases that need review attention first using the primary target `review_risk_24m_proxy_target`, available application-level data, and transparent business rules. It should not be used as the basis for automatic approval or rejection.

## What The System Does

The app supports five practical workflows:

1. `single guarantee review`
   Produces a review risk score, review risk level, suggested action, and key risk factors for one application.
2. `batch guarantee review`
   Scores uploaded CSV/Excel records and exports an officer-friendly `Guarantee Loan Review` file for portfolio review queues.
3. `portfolio dashboard`
   Shows Low/Medium/High review-risk counts, average review risk score, high-risk loans, recommendation summaries, sector summaries, and exposure by risk level.
4. `secondary status signal`
   Keeps the existing `business_status` / status model only as supporting context. Status prediction is not the main system output.
5. `dataset audit`
   Checks target distribution, missing values, duplicates, available features, and missing behavioral repayment columns.

## Main Outputs

- `review_risk_24m_proxy_target`
  Main training target. This is a 24-month proxy review-risk target where `1` means the case needs review attention / high-risk proxy and `0` means normal case / no serious review-risk signal.
- `review_risk_score`
  Main model output. Relative review risk from 0.0 to 1.0 internally and 0-100 in the UI/export.
- `review_risk_level`
  `Low`, `Medium`, or `High`.
- `recommendation`
  Business review guidance for a human officer.
- `risk_factors`
  Rule-supported reasons such as high loan-to-guarantee ratio, low borrower score, high interest rate, long tenure, large loan amount, limited staff count, or sector requiring careful review.
- `predicted_status`
  Existing secondary status signal. It supports review context only and must not control the main recommendation.

Legacy compatibility columns such as `diagnostic_claimed_probability`, `diagnostic_risk_score`, `diagnostic_risk_level`, `claimed_probability`, and `claim_risk_label` may still exist internally so older app paths and saved artifacts continue to work. The batch business view/export hides those technical fields by default and instead surfaces officer-ready columns such as `Review Risk Score (0-100)`, `Review Priority`, `Main Risk Reasons`, `Recommended Action`, `Data Quality Status`, and `Missing Information`.

The default batch download is `guarantee_review_business_export.csv`. An Excel export is also available with:

- `Business Review Results`
- `Portfolio Summary`
- `Column Guide`

## Risk Level Rules

- `High`: score >= 0.70
- `Medium`: 0.40 <= score < 0.70
- `Low`: score < 0.40

If a model probability is available, the review score combines:

- 60% model probability
- 40% rule-based score

If the model probability is unavailable, the system uses the rule-based score only.

## Recommendation Rules

- High Risk: `Senior officer review required. Verify collateral or guarantee coverage, review repayment/performance indicators, and prioritize this case before lower-risk cases.`
- Medium Risk: `Review supporting documents, check borrower and guarantee details, and monitor exposure.`
- Low Risk: `Normal monitoring.`

These are suggested actions for human review, not automatic approval or rejection decisions.

## Important Model Interpretation

The main model quality should be judged by business-priority metrics, not accuracy alone. Use ROC-AUC, PR-AUC, recall, false negatives, F1-score, top 10% capture rate, and top 20% capture rate to decide whether the model is production-ready, internal-use only, prototype-only, or diagnostic-only.

Older saved artifacts may still show a diagnostic claim/status model because they were trained before the final target design. Retrain `src.train_claim_model` to produce the primary artifacts:

- `models/review_risk_24m_model.pkl`
- `reports/review_risk_24m_metrics.json`
- `models/review_risk_24m_feature_columns.json`
- `reports/review_risk_24m_calibration_report.csv`

The dataset does not currently include strong behavioral risk signals such as:

- days past due
- missed payment count
- overdue amount
- repayment ratio
- restructuring flag
- previous default count
- previous claim count

Because those repayment features are missing, review risk is based mainly on static application-level data. The system is therefore positioned as decision support rather than automated approval, default prediction, or claim prediction.

## Repository Layout

- `app/streamlit_app.py`
  Main Streamlit Loan Decision Support System.
- `src/decision_support.py`
  Business-rule review score, risk level, recommendation, risk factor explanation, and dataset audit helpers.
- `config/risk_policy.json`
  Configurable review-risk weights, thresholds, and risk-level cutoffs used by the business-rule layer.
- `src/train_status_model.py`
  Existing 3-class business status model workflow.
- `src/train_claim_model.py`
  Primary 24-month review-risk model workflow. It also saves backward-compatible claim-model filenames so older app paths continue to work.
- `src/batch_schema.py`
  Batch upload schema and normalization helpers.
- `src/artifacts.py`
  Artifact loading, validation, and manifest handling.
- `reports/`
  Metrics, comparisons, diagnostics, and quality reports.
- `models/`
  Saved model artifacts.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running The App

```bash
streamlit run app/streamlit_app.py
```

## Training And Checks

Train the existing status signal:

```bash
python -m src.train_status_model
```

Train the primary 24-month review-risk model:

```bash
python -m src.train_claim_model --split-strategy auto
```

Run artifact health checks:

```bash
python -m src.healthcheck
```

Run the decision-support tests:

```bash
python -m unittest discover -s tests
```

## Rule-Only Dashboard Mode

If saved model artifacts are unavailable, the portfolio dashboard can still run from the raw dataset using business-rule review scoring only. In that mode, model-assisted status signals are hidden or marked unavailable, while review risk score, risk level, recommendation, risk factors, data quality score, and review priority rank remain available.

## Responsible Use

This system is for internal review support only. It helps prioritize applications, explain risk factors, and summarize portfolio monitoring views. A qualified human officer should make the final decision using policy, documentation, borrower context, collateral, repayment information when available, and normal approval controls.
