# Telco Customer Churn Analysis

## Project Overview
Exploratory data analysis of 7,043 telecom customers to identify key drivers of customer churn (overall churn rate: **26.5%**) and segment high-risk groups.

## Key Insights
- **Contract Type:** Month-to-month customers churn at **42.7%**, compared to just **2.8%** on two-year contracts.
- **Customer Tenure:** New customers within their first 12 months show a **47.4%** churn rate.
- **High-Risk Segment:** New month-to-month customers paying via electronic check represent **13.5%** of the customer base, yet **63.1%** of them churned.

## Tech Stack
- **Language:** Python
- **Data Analysis & Visualization:** Pandas, Matplotlib

## Project Structure
- `src/` — data cleaning, transformation, and analysis modules
- `reports/` — generated charts and summary outputs
- `tests/` — unit tests for data processing logic
- `main.py` — entry point to run the analysis pipeline
- `requirements.txt` — project dependencies

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the analysis:
   ```bash
   python main.py
   ```
