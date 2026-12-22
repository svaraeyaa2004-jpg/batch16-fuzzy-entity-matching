# Batch 16 Fuzzy String Matching & Entity Standardization

Configuration-driven Python pipeline (`src/standardize_vendors.py`) for normalizing noisy Life Sciences vendor invoice names using regex, scoring matches against `data/incoming/master_vendors.csv` with `rapidfuzz` (`token_sort_ratio`), and routing records using an `85.0` threshold. High-confidence matches load into PostgreSQL (`stg_standardized_vendor_invoices`, with SQLite fallback support), sub-threshold records export to `output/manual_review_vendors.csv`, and dual logs write to stdout and `logs/fuzzy_matching.log`.

## Setup & Run

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
