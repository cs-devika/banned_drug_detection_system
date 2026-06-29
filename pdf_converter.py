# -*- coding: utf-8 -*-
"""
pdf_converter.py
─────────────────────────────────────────────────────────────
Converts the monthly NSQ Alert PDF from CDSCO into a CSV file
that drug_matcher.py uses for lookups.

Also contains load_initial_dataset() which pre-loads the
March 2025 NSQ data so the app works immediately without
any PDF upload.
─────────────────────────────────────────────────────────────
"""

import pdfplumber
import pandas as pd
import os


def _clean(val):
    """Strips newlines and extra whitespace from a cell value."""
    if val is None:
        return ""
    return str(val).replace('\n', ' ').strip()


def convert_pdf_to_csv(pdf_path, csv_path="nsq_data.csv"):
    """
    Reads a CDSCO NSQ Alert PDF and extracts the drug table to CSV.
    Cumulative: It appends to the existing CSV instead of overwriting.
    """
    all_rows = []
    headers  = None

    print(f"📄 Reading PDF: {pdf_path}")

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                for table in tables:
                    if not table: continue
                    for row in table:
                        if not row or not any(c for c in row): continue
                        cleaned = [_clean(c) for c in row]
                        row_text = " ".join(cleaned).lower()
                        # Detect header row
                        if headers is None and any(kw in row_text for kw in ['drug name', 'product', 'batch', 's.no']):
                            headers = cleaned
                            continue
                        if headers:
                            all_rows.append(cleaned)
    except Exception as e:
        print(f"❌ PDF read error: {e}")
        return False

    if not all_rows:
        return False

    if not headers:
        headers = ["S.No", "Product/Drug Name", "Batch No.", "Manufacturing Date", "Expiry Date", "Manufactured By", "NSQ Result", "Reported by Laboratory"]

    # --- Processing with Pandas ---
    df_new = pd.DataFrame(all_rows, columns=headers[:len(all_rows[0])])
    
    # Identify key columns
    name_col = next((c for c in df_new.columns if any(k in c.lower() for k in ['drug', 'product', 'name'])), None)
    batch_col = next((c for c in df_new.columns if any(k in c.lower() for k in ['batch'])), None)
    result_col = next((c for c in df_new.columns if any(k in c.lower() for k in ['result', 'nsq'])), None)

    if not name_col: return False

    # Clean data
    df_new = df_new[df_new[name_col].str.strip() != ""]
    
    # ➕ ADD METADATA
    now = datetime.now()
    df_new['AlertDate'] = now.strftime("%Y-%m-%d")
    
    # Handle NSQ vs Spurious
    def get_type_and_restriction(row):
        res = str(row.get(result_col, "")).lower()
        if "spurious" in res or "misbranded" in res:
            return "SPURIOUS", 999  # 999 months = effectively forever
        return "NSQ", 12           # Default 12 months for standard NSQ

    if result_col:
        types_and_res = df_new.apply(get_type_and_restriction, axis=1)
        df_new['AlertType'] = [t[0] for t in types_and_res]
        df_new['RestrictionMonths'] = [t[1] for t in types_and_res]
    else:
        df_new['AlertType'] = "NSQ"
        df_new['RestrictionMonths'] = 12

    # --- MERGE WITH EXISTING ---
    if os.path.exists(csv_path):
        try:
            df_old = pd.read_csv(csv_path)
            # Standardize columns for merge
            for col in df_new.columns:
                if col not in df_old.columns: df_old[col] = None
            
            # Combine and drop duplicates (same drug + same batch)
            # Using subset avoids re-adding identical alerts if the user uploads the same PDF twice
            combined = pd.concat([df_old, df_new], ignore_index=True)
            if batch_col:
                combined = combined.drop_duplicates(subset=[name_col, batch_col], keep='last')
            else:
                combined = combined.drop_duplicates(subset=[name_col], keep='last')
            df_final = combined
        except Exception as e:
            print(f"⚠️ Error merging: {e}. Starting fresh.")
            df_final = df_new
    else:
        df_final = df_new

    df_final.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✅ Synced: {csv_path} ({len(df_final)} total records)")
    return True


def load_initial_dataset():
    """
    Creates nsq_data.csv from the March 2025 CDSCO NSQ Alert
    (hardcoded) so the app works on first launch without any upload.
    """
    data = [
        {
            "S.No": "1",
            "Product/Drug Name": "Amoxicillin Sodium and Clavulanate Potassium (Sterile) 5:1",
            "Batch No.": "4032409004",
            "Manufacturing Date": "09/2024",
            "Expiry Date": "08/2028",
            "Manufactured By": "M/s. Shandong New Time Pharmaceuticals Co. Ltd., China",
            "NSQ Result": "Particulate Matter",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "2",
            "Product/Drug Name": "Pantoprazole GastroResistant Tablets IP (Pantoshang-40)",
            "Batch No.": "SP240165",
            "Manufacturing Date": "06/2024",
            "Expiry Date": "05/2026",
            "Manufactured By": "M/s. Shangrila Industries (P) Ltd., East Sikkim",
            "NSQ Result": "Dissolution (Buffer Stage)",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "3",
            "Product/Drug Name": "Pantoprazole tablets IP 40 mg",
            "Batch No.": "0081",
            "Manufacturing Date": "05/2024",
            "Expiry Date": "04/2026",
            "Manufactured By": "M/s. Hindustan Antibiotics Ltd., Pimpri, Pune",
            "NSQ Result": "Dissolution (Buffer Stage)",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "4",
            "Product/Drug Name": "Adrenaline Bitartrate Injection IP (Reoline Injection)",
            "Batch No.": "AD-204",
            "Manufacturing Date": "11/2024",
            "Expiry Date": "04/2026",
            "Manufactured By": "M/s. Rathi Laboratories (Hindustan) Pvt. Ltd., Patna",
            "NSQ Result": "Appearance of solution, Particulate matter and Description",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "5",
            "Product/Drug Name": "Bupivacaine Hydrochloride In Dextrose Injection USP",
            "Batch No.": "AA4009",
            "Manufacturing Date": "03/2024",
            "Expiry Date": "02/2026",
            "Manufactured By": "M/s. Aishwarya Healthcare, South Sikkim",
            "NSQ Result": "Particulate matter (visible) and Description",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "6",
            "Product/Drug Name": "Montelukast and Levocetirizine Tablet (Dumont-L)",
            "Batch No.": "DML 062",
            "Manufacturing Date": "12/2024",
            "Expiry Date": "11/2027",
            "Manufactured By": "M/s. Hygeia Pharmaceuticals Mfg (P) Ltd., West Bengal",
            "NSQ Result": "Dissolution of Levocetirizine Hydrochloride and Montelukast",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "7",
            "Product/Drug Name": "Nitrazepam Tablets I.P. 10 mg (Nitravet-10)",
            "Batch No.": "AXI23003P",
            "Manufacturing Date": "09/2023",
            "Expiry Date": "02/2028",
            "Manufactured By": "M/s. Anglo-French Drugs & Industries Limited, Bengaluru",
            "NSQ Result": "Spurious - Identification and Assay of Nitrazepam",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "8",
            "Product/Drug Name": "Vitamin B Complex Syrup (B-Complex Syrup)",
            "Batch No.": "BOB-2440",
            "Manufacturing Date": "06/2024",
            "Expiry Date": "11/2025",
            "Manufactured By": "M/s. Apple Formulations Pvt. Ltd., Roorkee",
            "NSQ Result": "Assay of Vitamin B12",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "9",
            "Product/Drug Name": "Vitamin C Vitamin B12 Folic Acid and Niacinamide Injection (Curevit-12)",
            "Batch No.": "CP-937",
            "Manufacturing Date": "12/2024",
            "Expiry Date": "05/2026",
            "Manufactured By": "M/s. Pharma Cure Laboratories, Jalandhar",
            "NSQ Result": "Particulate Matter and Description",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "10",
            "Product/Drug Name": "Itraconazole Capsules BP 100 mg (Fungis-100)",
            "Batch No.": "C4050",
            "Manufacturing Date": "06/2024",
            "Expiry Date": "05/2026",
            "Manufactured By": "M/s. Merril Pharma Pvt. Ltd., Ahmedabad, Gujarat",
            "NSQ Result": "Dissolution",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "11",
            "Product/Drug Name": "Gentamicin Sulphate Injection IP (GENTAMICIN)",
            "Batch No.": "GN-37",
            "Manufacturing Date": "09/2024",
            "Expiry Date": "08/2026",
            "Manufactured By": "M/s. Amba Research Laboratories, Patna",
            "NSQ Result": "Sterility, Particulate Matter and Description",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "12",
            "Product/Drug Name": "Ceftriaxone and Sulbactam for Injection IP (Cefamed-S)",
            "Batch No.": "B4CT05E",
            "Manufacturing Date": "10/2024",
            "Expiry Date": "09/2026",
            "Manufactured By": "M/s. Lenus Lifecare Pvt. Ltd., Solan, H.P.",
            "NSQ Result": "Clarity of Solution, Particulate matter and Description",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "13",
            "Product/Drug Name": "Pantoprazole Sodium Gastro-Resistant and Domperidone Prolonged-Release Capsules IP (Pantoryl-DSR)",
            "Batch No.": "MC-24229",
            "Manufacturing Date": "04/2024",
            "Expiry Date": "03/2026",
            "Manufactured By": "M/s. Matins Healthcare Pvt. Ltd., SIDCUL, Haridwar",
            "NSQ Result": "Dissolution of Pantoprazole Sodium in Buffer stage",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "14",
            "Product/Drug Name": "Dexamethasone Sodium Phosphate Injection IP (Dexagain Injection)",
            "Batch No.": "VHI274001",
            "Manufacturing Date": "12/2024",
            "Expiry Date": "11/2026",
            "Manufactured By": "M/s. Vidit Healthcare, Paonta Sahib, Sirmour, H.P.",
            "NSQ Result": "Assay of Dexamethasone Sodium Phosphate",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "15",
            "Product/Drug Name": "Calcium Carbonate 500 mg + VIT. D3 250 IU TABLETS IP (CALXIA 500)",
            "Batch No.": "GTL1258",
            "Manufacturing Date": "12/2024",
            "Expiry Date": "11/2026",
            "Manufactured By": "M/s. Gidsha Pharmaceuticals, Dahod, Gujarat",
            "NSQ Result": "Dissolution (for Calcium)",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "16",
            "Product/Drug Name": "Alprazolam Tablets I.P. 0.50 mg (Calmpik-05)",
            "Batch No.": "AT24266",
            "Manufacturing Date": "07/2024",
            "Expiry Date": "06/2027",
            "Manufactured By": "M/s. Aarpik Pharmaceuticals Pvt. Ltd., Ahmedabad",
            "NSQ Result": "Dissolution",
            "Reported by Laboratory": "RDTL, Guwahati"
        },
        {
            "S.No": "17",
            "Product/Drug Name": "Telmisartan Tablets I.P. (DV-TELMI-40)",
            "Batch No.": "GTE2206",
            "Manufacturing Date": "08/2024",
            "Expiry Date": "07/2026",
            "Manufactured By": "M/s. Digital Vision, Sirmour, H.P.",
            "NSQ Result": "Dissolution",
            "Reported by Laboratory": "RDTL, Guwahati"
        },
        {
            "S.No": "18",
            "Product/Drug Name": "Domperidone Suspension IP",
            "Batch No.": "DPS3-24-225",
            "Manufacturing Date": "08/2024",
            "Expiry Date": "07/2026",
            "Manufactured By": "M/s. Ornate Labs Pvt. Ltd., Muzaffarpur",
            "NSQ Result": "Total aerobic viable count and Assay of Domperidone",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "19",
            "Product/Drug Name": "Atorvastatin Tablets IP (GATOVAS-20)",
            "Batch No.": "CT24250423",
            "Manufacturing Date": "06/2024",
            "Expiry Date": "05/2026",
            "Manufactured By": "M/s. CMG Biotech Pvt. Ltd., Himachal Pradesh",
            "NSQ Result": "Related substances",
            "Reported by Laboratory": "CDTL-Mumbai"
        },
        {
            "S.No": "20",
            "Product/Drug Name": "Iron Sucrose Injection USP (I-PIC)",
            "Batch No.": "A24105K",
            "Manufacturing Date": "06/2024",
            "Expiry Date": "05/2026",
            "Manufactured By": "M/s. Pace Biotech, Paonta Sahib, Sirmour, H.P.",
            "NSQ Result": "Particulate matter in Injections",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "21",
            "Product/Drug Name": "Sacubitril and Valsartan Tablets 50 mg (SVJAJ 50)",
            "Batch No.": "SVA04H24C",
            "Manufacturing Date": "08/2024",
            "Expiry Date": "07/2026",
            "Manufactured By": "M/s. Bajaj Healthcare Ltd., Vadodara, Gujarat",
            "NSQ Result": "Assay of Sacubitril and Valsartan",
            "Reported by Laboratory": "CDTL-Mumbai"
        },
        {
            "S.No": "22",
            "Product/Drug Name": "Rabeprazole Sodium Injection I.P.",
            "Batch No.": "MD23H29",
            "Manufacturing Date": "08/2023",
            "Expiry Date": "07/2025",
            "Manufactured By": "M/s. Martin and Brown Bio-sciences, Baddi, Solan, H.P.",
            "NSQ Result": "Particulate matter, Related Substances, Clarity of solution, pH, Assay",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "23",
            "Product/Drug Name": "Cholecalciferol Vitamin D3 60000 IU Granule Sachet",
            "Batch No.": "TPD24015",
            "Manufacturing Date": "07/2024",
            "Expiry Date": "06/2026",
            "Manufactured By": "M/s. Affy Parenterals, Baddi, Solan, H.P.",
            "NSQ Result": "Assay/content of Cholecalciferol (Vitamin D3)",
            "Reported by Laboratory": "CDL, Kolkata"
        },
        {
            "S.No": "24",
            "Product/Drug Name": "Albendazole Tablets I.P. (DV-BEND 400)",
            "Batch No.": "GTE1974",
            "Manufacturing Date": "07/2024",
            "Expiry Date": "06/2026",
            "Manufactured By": "M/s. Digital Vision, Kala-Amb, Sirmour, H.P.",
            "NSQ Result": "Dissolution",
            "Reported by Laboratory": "CDTL-Mumbai"
        },
        {
            "S.No": "25",
            "Product/Drug Name": "Gentamicin Sulphate Injection I.P. 30 ml (Gentalab)",
            "Batch No.": "OGNI-037",
            "Manufacturing Date": "07/2024",
            "Expiry Date": "06/2026",
            "Manufactured By": "M/s. Laborate Pharmaceuticals India Ltd., Paonta Sahib, H.P.",
            "NSQ Result": "Particulate matter and Description",
            "Reported by Laboratory": "CDL, Kolkata"
        },
    ]

    now = "2025-03-30"
    for item in data:
        item["AlertDate"] = now
        item["AlertType"] = "NSQ"
        item["RestrictionMonths"] = 12

    df = pd.DataFrame(data)
    df.to_csv("nsq_data.csv", index=False, encoding='utf-8')
    print(f"✅ Initial NSQ dataset loaded — {len(df)} drugs from March 2025 alert.")
    return True
