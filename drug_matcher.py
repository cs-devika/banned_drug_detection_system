# -*- coding: utf-8 -*-
"""
drug_matcher.py
─────────────────────────────────────────────────────────────
Loads the NSQ dataset (CSV) and checks if a detected drug
is flagged as Not of Standard Quality.

Uses fuzzy matching so slight spelling differences, OCR typos,
or shortened names still get caught.
─────────────────────────────────────────────────────────────
"""

import pandas as pd
from fuzzywuzzy import fuzz, process
from datetime import datetime
import os
import re

NSQ_CSV = "nsq_data.csv"


# ─────────────────────────────────────────────────────────────
# Load dataset
# ─────────────────────────────────────────────────────────────
def load_dataset():
    """Loads NSQ CSV. Returns empty DataFrame if file missing."""
    if not os.path.exists(NSQ_CSV):
        print(f"⚠️  Dataset not found: {NSQ_CSV}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(NSQ_CSV)
        df.columns = [col.strip() for col in df.columns]
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────
# Expiry check
# ─────────────────────────────────────────────────────────────
def check_expiry(exp_date_str):
    """
    Returns True if the drug is expired.
    Handles MM/YYYY and MM-YYYY formats.
    A drug is expired if today is past the last day of the expiry month.
    """
    if not exp_date_str:
        return False

    try:
        parts = re.split(r'[/\-]', exp_date_str.strip())
        if len(parts) == 2:
            month = int(parts[0])
            year  = int(parts[1])
            if year < 100:
                year += 2000

            # Expiry = first day of the month AFTER the stated month
            if month == 12:
                expiry = datetime(year + 1, 1, 1)
            else:
                expiry = datetime(year, month + 1, 1)

            return expiry < datetime.now()
    except Exception as e:
        print(f"Expiry parse error for '{exp_date_str}': {e}")

    return False


# ─────────────────────────────────────────────────────────────
# Find drug name column in dataset
# ─────────────────────────────────────────────────────────────
def _get_name_column(df):
    """Returns the column name that contains drug/product names."""
    for col in df.columns:
        if any(kw in col.lower() for kw in ['drug', 'product', 'name', 'medicine']):
            return col
    # Fallback: second column (first is usually S.No)
    return df.columns[1] if len(df.columns) > 1 else df.columns[0]


# ─────────────────────────────────────────────────────────────
# Main drug check
# ─────────────────────────────────────────────────────────────
def check_drug(drug_name, batch_no=None, exp_date=None):
    """
    Checks if a drug is in the NSQ list.

    Parameters:
        drug_name  : extracted or manually entered name
        batch_no   : batch number (optional, improves precision)
        exp_date   : expiry date string like "05/2026" (optional)

    Returns dict with:
        status       : 'NSQ' | 'EXPIRED' | 'POSSIBLE_MATCH' | 'SAFE' | 'UNKNOWN'
        message      : human-readable explanation
        match_score  : 0–100 fuzzy confidence
        + details from dataset row
    """

    result = {
        "status": "UNKNOWN",
        "message": "Drug not found in database. Please verify manually with a pharmacist.",
        "match_score": 0,
        "nsq_reason": None,
        "manufacturer": None,
        "matched_name": None,
        "batch_in_db": None,
        "db_expiry": None,
        "is_expired": False
    }

    # ── Check expiry first ────────────────────────────────
    is_expired = check_expiry(exp_date)
    if is_expired:
        result["is_expired"] = True
        result["status"]     = "EXPIRED"
        result["message"]    = "⛔ This medicine is EXPIRED. Do not consume!"

    # ── Validate drug name ────────────────────────────────
    if not drug_name or not str(drug_name).strip():
        if not is_expired:
            result["message"] = "Could not extract drug name from image. Try manual entry."
        return result

    drug_name = str(drug_name).strip()

    # ── Load dataset ──────────────────────────────────────
    df = load_dataset()

    if df.empty:
        if not is_expired:
            result["message"] = "NSQ dataset not loaded. Please upload via Admin panel."
        return result

    name_col = _get_name_column(df)
    drug_list = df[name_col].dropna().astype(str).tolist()

    if not drug_list:
        return result

    # ── Fuzzy matching ────────────────────────────────────
    # token_sort_ratio handles word order differences:
    #   "Pantoprazole Tablets IP 40mg" matches "Pantoprazole tablets 40"
    matches = process.extract(
        drug_name,
        drug_list,
        scorer=fuzz.token_sort_ratio,
        limit=3
    )
    if not matches:
       if not is_expired:
          result["status"]  = "SAFE"
          result["message"] = "✅ Not found in NSQ list. Appears safe — always verify with a pharmacist."
       return result

# ✅ Correct handling
    best_match, score = matches[0]

    result["match_score"]  = score
    result["matched_name"] = best_match

    

    # ── HIGH confidence (≥65%) → Check Restriction ────────
    if score >= 65:
        matched_rows = df[df[name_col].astype(str) == best_match]

        if batch_no and "Batch No." in df.columns:
            # Try exact batch match
            batch_rows = df[df["Batch No."].astype(str).str.upper() == str(batch_no).upper()]
            if not batch_rows.empty:
                matched_rows = batch_rows

        if not matched_rows.empty:
            row = matched_rows.iloc[0]
            
            # --- DYNAMIC RESTRICTION LOGIC ---
            alert_date_str = str(row.get('AlertDate', '2025-01-01'))
            res_months = int(row.get('RestrictionMonths', 12))
            alert_type = str(row.get('AlertType', 'NSQ'))

            try:
                alert_date = datetime.strptime(alert_date_str, "%Y-%m-%d")
                # Add months (approximated)
                restricted_until = alert_date + pd.DateOffset(months=res_months)
                is_currently_restricted = datetime.now() < restricted_until
            except:
                is_currently_restricted = True
                restricted_until = "Permanent"

            if is_currently_restricted:
                result["status"] = "NSQ" if alert_type == "NSQ" else "SPURIOUS"
                result["message"] = (
                    "⚠️ WARNING: This drug is NOT of Standard Quality (NSQ)!" 
                    if alert_type == "NSQ" else 
                    "🚨 DANGER: This drug is flagged as SPURIOUS (Fake/Adulterated)! DO NOT CONSUME!"
                )
                result["alert_type"] = alert_type
                result["flagged_date"] = alert_date_str
                result["restricted_until"] = str(restricted_until).split(' ')[0]
            else:
                # Restriction expired, but we still warn it was previously flagged
                result["status"] = "PREVIOUSLY_FLAGGED"
                result["message"] = f"ℹ️ This drug was previously flagged as {alert_type} on {alert_date_str}, but the restriction period has passed. Use with caution."
                result["flagged_date"] = alert_date_str

            # Pull extra details
            for col_key, result_key in [
                ("Batch No.",       "batch_in_db"),
                ("Manufactured By", "manufacturer"),
                ("NSQ Result",      "nsq_reason"),
            ]:
                if col_key in df.columns:
                    val = str(row.get(col_key, "")).strip()
                    if val and val != "nan": result[result_key] = val

            # db_expiry
            for ecol in ["Expiry Date", "Expiry\nDate", "Expiry date"]:
                if ecol in df.columns:
                    v = str(row.get(ecol, "")).strip()
                    if v and v != "nan": result["db_expiry"] = v; break

    # ── MEDIUM confidence (45–64%) → possible match ───────
    elif score >= 45:
        result["status"]  = "POSSIBLE_MATCH"
        result["message"] = (
            f"Possible NSQ match found (confidence: {score}%). "
            "Please verify the drug name manually."
        )

    # ── LOW confidence (<45%) → likely safe ───────────────
    else:
        if not is_expired:
            result["status"]  = "SAFE"
            result["message"] = "✅ Not found in NSQ list. Appears safe — always verify with a pharmacist."

    return result
