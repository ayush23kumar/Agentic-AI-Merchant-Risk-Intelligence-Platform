# Agentic AI Merchant Risk Intelligence Platform

A beginner-friendly fintech analytics demo that analyses merchant transaction patterns, identifies unusual behaviour, assigns explainable risk scores, and creates a downloadable risk register.

## Features

- Built-in fictional merchant transaction dataset.
- Upload your own **synthetic/test CSV**.
- Four-stage agent-style workflow: Data Analyst, Anomaly Agent, Policy Agent, Risk Analyst.
- Isolation Forest anomaly detection plus transparent policy signals.
- Merchant-level risk score (0–100), reasons, and suggested next step.
- Interactive charts and downloadable CSV report.

## Tech stack

Python, Streamlit, Pandas, NumPy, scikit-learn (Isolation Forest), Plotly.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV format

Required columns:

- `merchant_id`: merchant identifier
- `amount`: transaction amount (numeric)

Optional columns:

- `category`
- `country`
- `transactions_last_hour`
- `chargeback_rate`: decimal from 0 to 1 (for example, 0.04 = 4%)
- `is_new_device`: 1 for yes, 0 for no

If optional columns are absent, safe defaults are applied.

## Agent-style workflow

1. **Data Analyst** validates and prepares the dataset.
2. **Anomaly Agent** uses Isolation Forest to flag unusual combinations of amount, velocity, and chargeback rate.
3. **Policy Agent** applies explicit thresholds for high amounts, transaction velocity, chargebacks, and new-device signals.
4. **Risk Analyst** combines signals into a 0–100 score and a suggested next step.

This is an orchestrated, explainable agent-style pipeline. It does not use an LLM or autonomous external tools in this version; the stages are deterministic and reproducible.

## Deploy on Render

The repository includes a Dockerfile and `render.yaml`.

1. Open https://dashboard.render.com/
2. Choose **New + → Web Service** and connect this GitHub repository.
3. Select the `main` branch. Render should detect the Docker runtime.
4. Choose the Free plan if available and deploy.
5. Wait for the service to become Live, then open its URL.

## Important limitations

- Uses fictional/demo data and heuristic thresholds; scores are not validated for real banking decisions.
- Isolation Forest finds statistical outliers, not confirmed fraud.
- No real-time payment integration, customer identity data, LLM agent, or production case-management workflow.
- Not a credit, investment, legal, compliance, or fraud decision product.
- Never upload real customer or confidential financial data to this demo.
