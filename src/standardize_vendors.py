

import configparser
import logging
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple

import pandas as pd
from rapidfuzz import fuzz, process
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


# =====================================================================
# PART A: Configuration, Logging & Schema Initialization
# =====================================================================

def load_config(config_path: Path) -> configparser.ConfigParser:
    """Part A.1 - Load runtime settings from INI file without hardcoding."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    return parser


def ensure_directories(dirs: List[Path]) -> None:
    """Part A.2 - Create required output/log directories if they do not exist."""
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logger(log_file: Path) -> logging.Logger:
    """Part A.3 - Configure dual logging (stdout + disk file) matching screenshot format."""
    logger = logging.getLogger("vendor_standardizer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(message)s",
        datefmt="%d/%m/%Y %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def create_db_engine(config: configparser.ConfigParser, logger: logging.Logger) -> Engine:
    """Part A.4 (helper) - Build SQLAlchemy engine for PostgreSQL or SQLite fallback."""
    db_cfg = config["database"]
    use_sqlite = db_cfg.getboolean("use_sqlite_fallback", fallback=False)

    if use_sqlite:
        sqlite_path = db_cfg.get("sqlite_path", "pharma_ops.db")
        engine_url = f"sqlite:///{sqlite_path}"
        logger.info(f"Using SQLite fallback database: {sqlite_path}")
    else:
        host = db_cfg["host"]
        port = db_cfg["port"]
        dbname = db_cfg["dbname"]
        user = db_cfg["user"]
        password = db_cfg["password"]
        engine_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}"
        logger.info(f"Connecting to PostgreSQL database: {dbname}")

    return create_engine(engine_url, future=True)


def initialize_schema(engine: Engine, sql_file: Path, logger: logging.Logger) -> None:
    """Part A.4 - Execute DDL SQL script inside an explicit transaction block."""
    ddl_sql = sql_file.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in ddl_sql.split(";") if stmt.strip()]

    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))

    logger.info("Table available: stg_standardized_vendor_invoices")


# =====================================================================
# PART B: Regex Normalization Architecture
# =====================================================================

def normalize_vendor_name(text_value: str) -> str:
    """Part B - Pure function to normalize raw/master vendor names using regex."""
    cleaned = str(text_value).lower().strip()
    cleaned = re.sub(r"\bpharma\b", "pharmaceuticals", cleaned)
    cleaned = re.sub(r"\bres\b", "research", cleaned)

    legal_suffix_pattern = (
        r"\b(pvt|private|ltd|limited|inc|incorporated|llc|llp|corp|corporation|ag|gmbh)\b"
    )
    cleaned = re.sub(legal_suffix_pattern, " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# =====================================================================
# PART C: Fuzzy Matching Engine & Threshold Routing
# =====================================================================

def build_master_lookup(master_df: pd.DataFrame) -> Dict[str, Tuple[str, str]]:
    """Part C.1 - Map normalized master vendor names to (vendor_id, vendor_name)."""
    lookup: Dict[str, Tuple[str, str]] = {}
    for _, row in master_df.iterrows():
        vendor_id = str(row["vendor_id"]).strip()
        vendor_name = str(row["vendor_name"]).strip()
        norm_key = normalize_vendor_name(vendor_name)
        lookup[norm_key] = (vendor_id, vendor_name)
    return lookup


def match_and_route_invoices(
    invoices_df: pd.DataFrame,
    master_lookup: Dict[str, Tuple[str, str]],
    threshold: float,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Part C.2 & C.3 - Match invoices (EXACT / FUZZY) and route by threshold."""
    auto_matched_rows: List[dict] = []
    manual_review_rows: List[dict] = []

    master_keys = list(master_lookup.keys())
    exact_count = 0
    fuzzy_auto_count = 0
    review_count = 0

    for _, row in invoices_df.iterrows():
        invoice_id = str(row["invoice_id"]).strip()
        raw_name = str(row["raw_vendor_name"]).strip()
        amount = float(row["invoice_amount_usd"])
        invoice_date = str(row["invoice_date"]).strip()

        norm_raw = normalize_vendor_name(raw_name)

        if norm_raw in master_lookup:
            matched_id, matched_name = master_lookup[norm_raw]
            score = 100.00
            method = "EXACT"
            exact_count += 1
        else:
            result = process.extractOne(norm_raw, master_keys, scorer=fuzz.token_sort_ratio)
            if result is None:
                matched_id, matched_name, score = "NONE", "UNMATCHED", 0.00
            else:
                best_key, raw_score, _ = result
                matched_id, matched_name = master_lookup[best_key]
                score = round(float(raw_score), 2)
            method = "FUZZY"

        if score >= threshold:
            if method == "FUZZY":
                fuzzy_auto_count += 1
            auto_matched_rows.append(
                {
                    "invoice_id": invoice_id,
                    "raw_vendor_name": raw_name,
                    "matched_vendor_id": matched_id,
                    "matched_vendor_name": matched_name,
                    "similarity_score": score,
                    "match_method": method,
                    "invoice_amount_usd": amount,
                    "invoice_date": invoice_date,
                }
            )
            logger.info(f"{invoice_id} -> {matched_id} ({matched_name}) | {method} | score={score}")
        else:
            review_count += 1
            manual_review_rows.append(
                {
                    "invoice_id": invoice_id,
                    "raw_vendor_name": raw_name,
                    "invoice_amount_usd": amount,
                    "invoice_date": invoice_date,
                    "closest_candidate_id": matched_id,
                    "closest_candidate_name": matched_name,
                    "similarity_score": score,
                    "status": "REJECTED",
                }
            )
            logger.info(f"{invoice_id} -> MANUAL REVIEW | closest={matched_name} | score={score}")

    metrics = {
        "total": len(invoices_df),
        "exact": exact_count,
        "fuzzy_auto": fuzzy_auto_count,
        "manual_review": review_count,
    }
    return pd.DataFrame(auto_matched_rows), pd.DataFrame(manual_review_rows), metrics


# =====================================================================
# PART D: Persistence, Review Queue Export & Summary Logging
# =====================================================================

def persist_auto_matches(engine: Engine, matched_df: pd.DataFrame, logger: logging.Logger) -> int:
    """Part D.1 - Clear prior staging rows (idempotent reruns) and insert auto-matches."""
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM stg_standardized_vendor_invoices"))
        if not matched_df.empty:
            matched_df.to_sql(
                name="stg_standardized_vendor_invoices",
                con=conn,
                if_exists="append",
                index=False,
            )
    rows_loaded = len(matched_df)
    logger.info(f"Rows loaded: {rows_loaded}")
    return rows_loaded


def export_manual_review(review_df: pd.DataFrame, output_csv: Path, logger: logging.Logger) -> int:
    """Part D.2 - Export sub-threshold records to CSV without pandas index."""
    review_df.to_csv(output_csv, index=False)
    logger.info(f"Manual review rows exported: {len(review_df)}")
    return len(review_df)


def run_pipeline(config_path: Path = Path("config/settings.ini")) -> None:
    """Orchestrate Parts A -> D using Step-by-Step logging matching the reference image."""
    config = load_config(config_path)

    log_file = Path(config["paths"]["log_file"])
    review_csv = Path(config["paths"]["manual_review_csv"])
    master_csv = Path(config["paths"]["master_vendors_csv"])
    raw_csv = Path(config["paths"]["raw_invoices_csv"])
    sql_init_file = Path(config["paths"]["sql_init_file"])
    threshold = config["matching"].getfloat("auto_match_threshold", fallback=85.0)

    ensure_directories([log_file.parent, review_csv.parent])
    logger = setup_logger(log_file)

    logger.info("standardize_vendors.py started")

    logger.info("Step 1: Reading configuration file started.")
    logger.info("Step 1 completed successfully.")

    logger.info("Step 2: Resolving input and SQL paths started.")
    logger.info(f"Processing file: {raw_csv.name}")
    logger.info("Step 2 completed successfully.")

    logger.info("Step 3: Connecting to database started.")
    engine = create_db_engine(config, logger)
    logger.info("Step 3 completed successfully.")

    logger.info("Step 4: Initializing database tables started.")
    initialize_schema(engine, sql_init_file, logger)
    logger.info("Step 4 completed successfully.")

    logger.info("Step 5: Reading master vendors and raw invoices started.")
    master_df = pd.read_csv(master_csv)
    invoices_df = pd.read_csv(raw_csv)
    master_lookup = build_master_lookup(master_df)
    logger.info(f"Invoices found: {len(invoices_df)}")
    logger.info("Step 5 completed successfully.")

    logger.info("Step 6: Normalizing vendor names and fuzzy matching started.")
    matched_df, review_df, metrics = match_and_route_invoices(
        invoices_df=invoices_df,
        master_lookup=master_lookup,
        threshold=threshold,
        logger=logger,
    )
    logger.info("Step 6 completed successfully.")

    logger.info("Step 7: Persisting matched records and exporting review queue started.")
    persist_auto_matches(engine, matched_df, logger)
    export_manual_review(review_df, review_csv, logger)
    logger.info(
        "Summary | "
        f"Total invoices processed: {metrics['total']} | "
        f"Exact matches: {metrics['exact']} | "
        f"Fuzzy auto matches: {metrics['fuzzy_auto']} | "
        f"Manual review routed: {metrics['manual_review']}"
    )
    logger.info("Step 7 completed successfully.")


if __name__ == "__main__":
    run_pipeline()