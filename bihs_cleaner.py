#!/usr/bin/env python3
"""
bihs_cleaner.py
═══════════════
Primary cleaning module for BIHS household panel data (2011 & 2015 waves).

Pipeline (in order)
───────────────────
  1.  Load raw XLSX
  2.  Drop FCS-null rows          →  FtF-stratum exclusion (ROW drop, logged)
  3.  Drop 17 dd_* leakage cols   →  direct FCS components; strict leakage risk
  4.  Drop 3 dead columns         →  100% empty in 2011 (dist_water_min, etc.)
  5.  Drop 5 destabilised cols    →  module not administered in 2015 (asset_*)
  6.  Derive ID fields            →  hh_id_parent, hh_continuity
  7.  Derive target variables     →  fcs_class (3-class WFP BD), fcs_binary
  8.  Tag stratum switchers       →  hh_type inconsistent across waves
  9.  Tag single-wave households  →  present in 2011 only
  10. Emit clean DataFrame + write outputs + audit trail

Thresholds (citable)
─────────────────────
  WFP FSC Guidelines Bangladesh 2014; Maxwell et al. 2015 (FANTA/USAID);
  PMC9072750.
  Poor ≤ 28 | Borderline 28.1–42 | Acceptable > 42

Usage
─────
  CLI:    python bihs_cleaner.py [--data PATH] [--out DIR]
  Import: from bihs_cleaner import load_and_clean
          df_clean, audit = load_and_clean("path/to/raw.xlsx", out_dir="out/")
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA CONTRACT / CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# WFP Bangladesh-adapted FCS thresholds
# Cite: WFP FSC Guidelines Bangladesh 2014; Maxwell et al. 2015; PMC9072750
FCS_POOR_MAX       = 28.0   # Poor       : fcs ≤ 28
FCS_BORDERLINE_MAX = 42.0   # Borderline : 28 < fcs ≤ 42 | Acceptable : > 42

# 17 dietary diversity columns — DIRECT mathematical components of FCS
# Including ANY of these as features = target leakage; MUST be dropped
DD_LEAKAGE_COLS = [
    "dd_1_wheat",       # wheat flour (roti, bread, noodles)
    "dd_2_wheat",       # rice  [note: both dd_1 and dd_2 named 'wheat' in codebook]
    "dd_3_tubers",      # potatoes, cassava, matoke, other roots
    "dd_4_cereals",     # maize, sorghum, millet, barley
    "dd_5_vegetablse",  # vegetables  [codebook typo preserved]
    "dd_6_fruits",      # fruits / fruit juices
    "dd_7_beans",       # beans, lentils, peas, nuts
    "dd_8_eggs",        # eggs
    "dd_9_dairy",       # dairy (milk, cheese, yoghurt)
    "dd_10_meat",       # meat (goat, beef, lamb, pork)
    "dd_11_poultry",    # poultry (chicken, duck, pigeon)
    "dd_12_fish",       # fish (fresh and dry)
    "dd_13_oils",       # oil / fats (ghee, butter, vegetable oil)
    "dd_14_sugar",      # sugar, honey
    "dd_15_condiments", # condiments (spices, ketchup)
    "dd_16_nuts",       # nuts and seeds (ground nut, simsim, sunflower)
    "dd_17_alcohol",    # tobacco / alcohol
]

# Dead columns — 100% missing in 2011; cannot be used cross-wave
# (km analogues exist; _min variants and _water_km are dead)
DEAD_COLS = [
    "dist_water_min",
    "dist_school_min",
    "dist_water_km",
]

# Destabilised asset columns — same column name in 2015 but module not
# administered / recoded; 70–99.9% missing in 2015. "Same name ≠ same variable."
# Drop from cross-wave feature set; document in audit trail.
DESTABILISED_ASSET_COLS = [
    "asset_television",  # 70.1% missing in 2015
    "asset_radio",       # 96.1% missing in 2015
    "asset_motorbike",   # 95.0% missing in 2015
    "asset_tractor",     # 99.9% missing in 2015
    "asset_cartplough",  # 90.7% missing in 2015
]

# hh_type stratum codes  (data stores STRING labels, not integers)
HH_TYPE_FTF      = {"Feed the Future", "Feed the future(addi)"}  # FCS not collected
HH_TYPE_NATIONAL = {"National representative"}


# ─────────────────────────────────────────────────────────────────────────────
# LOGGER
# ─────────────────────────────────────────────────────────────────────────────

def _build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("bihs_cleaner")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.handlers.clear()
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────────────────────

def _load_raw(xlsx_path: Path, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Loading: {xlsx_path}")
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    logger.info(f"Raw shape : {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    for yr, grp in df.groupby("survey_year"):
        logger.info(f"  {yr} wave : {len(grp):,} rows")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — DROP FCS-NULL ROWS  (FtF-stratum exclusion)
# ─────────────────────────────────────────────────────────────────────────────

def _drop_ftf_rows(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    n_before     = len(df)
    fcs_null     = df["fcs"].isna()
    n_null       = fcs_null.sum()

    # Sanity: all nulls should be FtF stratum
    null_by_type = df.loc[fcs_null, "hh_type"].value_counts()
    logger.info(f"FCS-null rows by hh_type:\n{null_by_type.to_string()}")

    non_ftf_null = df.loc[fcs_null & ~df["hh_type"].isin(HH_TYPE_FTF)]
    if len(non_ftf_null) > 0:
        # Not necessarily an error — these are National representative households
        # with legitimate item non-response. We still drop them (complete-case on
        # target), but flag count and stratum for the audit trail.
        non_ftf_by_type = non_ftf_null["hh_type"].value_counts()
        logger.warning(
            f"AUDIT NOTE: {len(non_ftf_null)} FCS-null rows are outside FtF stratum "
            f"(dropping as complete-case on target regardless):\n{non_ftf_by_type.to_string()}"
        )

    df = df.loc[~fcs_null].copy()
    logger.info(
        f"Dropped {n_null:,} FCS-null rows (FtF-stratum exclusion, complete-case "
        f"on target). Remaining: {len(df):,} rows."
    )
    for yr, grp in df.groupby("survey_year"):
        logger.info(f"  Post-exclusion {yr} : {len(grp):,} rows")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — DROP DD_* LEAKAGE COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

def _drop_leakage_cols(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    # Also catch any dd_* columns not in our named list (e.g. future additions)
    all_dd_in_data = [c for c in df.columns if c.startswith("dd_")]
    named_present  = [c for c in DD_LEAKAGE_COLS if c in df.columns]
    named_absent   = [c for c in DD_LEAKAGE_COLS if c not in df.columns]
    unlisted_dd    = [c for c in all_dd_in_data if c not in DD_LEAKAGE_COLS]

    if named_absent:
        logger.warning(f"Named dd_ cols not found (check spelling): {named_absent}")
    if unlisted_dd:
        logger.warning(
            f"AUDIT FLAG: dd_* cols in data not in leakage list — "
            f"verify before modelling: {unlisted_dd}"
        )

    to_drop = named_present + unlisted_dd
    df      = df.drop(columns=to_drop)
    logger.info(
        f"Dropped {len(to_drop)} dd_* leakage columns "
        f"({len(named_present)} named + {len(unlisted_dd)} unlisted)."
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — DROP DEAD COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

def _drop_dead_cols(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    present = [c for c in DEAD_COLS if c in df.columns]
    absent  = [c for c in DEAD_COLS if c not in df.columns]

    if absent:
        logger.info(f"Dead cols already absent (already dropped upstream?): {absent}")

    for col in present:
        n_miss   = df[col].isna().sum()
        pct_miss = n_miss / len(df) * 100
        logger.info(f"  Dead col '{col}' : {n_miss:,} / {len(df):,} missing ({pct_miss:.1f}%)")

    df = df.drop(columns=present)
    logger.info(f"Dropped {len(present)} dead columns (100% empty in 2011 wave).")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — DROP DESTABILISED ASSET COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

def _handle_destabilised_cols(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    present = [c for c in DESTABILISED_ASSET_COLS if c in df.columns]
    absent  = [c for c in DESTABILISED_ASSET_COLS if c not in df.columns]

    if absent:
        logger.info(f"Destabilised cols already absent: {absent}")

    logger.info("Destabilised asset column missingness (same name ≠ same variable):")
    for col in present:
        for yr, grp in df.groupby("survey_year"):
            n_miss   = grp[col].isna().sum()
            pct_miss = n_miss / len(grp) * 100
            logger.info(f"  '{col}' — {yr} : {pct_miss:.1f}% missing ({n_miss:,}/{len(grp):,})")

    df = df.drop(columns=present)
    logger.info(
        f"Dropped {len(present)} destabilised asset columns. "
        f"These are excluded from the cross-wave schema contract."
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — DERIVE ID FIELDS
# ─────────────────────────────────────────────────────────────────────────────

def _derive_id_fields(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    a01           : raw household-instance ID (float); the unit for pooled rows.
    hh_id_parent  : floor(a01) — recovers a valid 2011 parent for ALL 2015 rows
                    including split-offs. Zero unlinked (verified).
    hh_continuity : household lineage role
        'hh_origin'  — 2011 rows (source wave); 2015 rows with suffix .0 (never
                       split) or .1 (lineal continuation of origin household)
        'hh_branch'  — 2015 rows with suffix .2 / .3 / .4 (branched-off households)

    Note on 2015 ID convention: when a 2011 household splits, the original is
    RENAMED to .1 (no .0 sibling exists for split households). .0 appears only
    for households that never split. Suffixes .2/.3/.4 are the new branches.
    """
    df = df.copy()

    # hh_id_parent
    df["hh_id_parent"] = np.floor(df["a01"]).astype(int)

    # Fractional suffix (round to 1 decimal avoids float precision issues)
    frac = (df["a01"] - np.floor(df["a01"])).round(1)

    # Vectorised assignment (faster than row-wise apply)
    df["hh_continuity"] = "unknown_suffix"
    df.loc[df["survey_year"] == 2011, "hh_continuity"] = "hh_origin"
    df.loc[(df["survey_year"] == 2015) & frac.isin([0.0, 0.1]), "hh_continuity"] = "hh_origin"
    df.loc[(df["survey_year"] == 2015) & frac.isin([0.2, 0.3, 0.4]), "hh_continuity"] = "hh_branch"

    # Audit
    cont_counts = df.groupby(["survey_year", "hh_continuity"]).size().rename("n")
    logger.info(f"hh_continuity distribution:\n{cont_counts.to_string()}")

    suffix_2015 = frac[df["survey_year"] == 2015].value_counts().sort_index()
    logger.info(f"2015 a01 suffix distribution:\n{suffix_2015.to_string()}")

    n_unknown = (df["hh_continuity"] == "unknown_suffix").sum()
    if n_unknown > 0:
        logger.warning(f"AUDIT FLAG: {n_unknown} rows have unexpected a01 suffix!")

    logger.info("Derived: hh_id_parent = floor(a01), hh_continuity (hh_origin / hh_branch).")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — DERIVE TARGET VARIABLES
# ─────────────────────────────────────────────────────────────────────────────

def _derive_targets(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    fcs_class  : 3-class WFP Bangladesh scheme
                   Poor       : fcs ≤ 28
                   Borderline : 28 < fcs ≤ 42
                   Acceptable : fcs > 42
                 Source: WFP FSC Guidelines Bangladesh 2014;
                         Maxwell et al. 2015 (FANTA/USAID); PMC9072750

    fcs_binary : binary collapse
                   Insecure : fcs ≤ 42  (Poor ∪ Borderline)
                   Secure   : fcs > 42
                 Rationale: 2015 test set has only ~46 Poor households;
                 binary safety net preserves class separation under extreme
                 imbalance without discarding the minority signal.
    """
    df = df.copy()

    # 3-class
    conds = [
        df["fcs"] <= FCS_POOR_MAX,
        (df["fcs"] > FCS_POOR_MAX) & (df["fcs"] <= FCS_BORDERLINE_MAX),
        df["fcs"] > FCS_BORDERLINE_MAX,
    ]
    df["fcs_class"]  = np.select(conds, ["Poor", "Borderline", "Acceptable"], default=pd.NA)

    # Binary (all FCS-null rows already dropped; no NA expected here)
    df["fcs_binary"] = np.where(df["fcs"] <= FCS_BORDERLINE_MAX, "Insecure", "Secure")

    # Audit: distributions per wave
    logger.info("─" * 50)
    for yr, grp in df.groupby("survey_year"):
        n_total = len(grp)
        logger.info(f"FCS class distribution — {yr} (n={n_total:,}):")
        for cls in ["Poor", "Borderline", "Acceptable"]:
            n   = (grp["fcs_class"] == cls).sum()
            pct = n / n_total * 100
            logger.info(f"    {cls:<12s} : {n:5,}  ({pct:.1f}%)")
        logger.info(f"FCS binary distribution — {yr}:")
        for cls in ["Insecure", "Secure"]:
            n   = (grp["fcs_binary"] == cls).sum()
            pct = n / n_total * 100
            logger.info(f"    {cls:<12s} : {n:5,}  ({pct:.1f}%)")
    logger.info("─" * 50)

    logger.info("Derived: fcs_class (3-class WFP BD), fcs_binary (Insecure/Secure).")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — TAG STRATUM SWITCHERS
# ─────────────────────────────────────────────────────────────────────────────

def _tag_stratum_switchers(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Households whose hh_type differs between 2011 and 2015.
    Prior audit found ~1,013 stratum-switchers; re-verified here.
    Flagged as stratum_switcher=1 on ALL rows belonging to that parent.
    """
    df = df.copy()

    # For each hh_id_parent, count distinct hh_type values across all rows
    type_nunique    = df.groupby("hh_id_parent")["hh_type"].nunique()
    switcher_parents = set(type_nunique[type_nunique > 1].index)

    logger.info(f"Stratum-switcher parent IDs : {len(switcher_parents):,}")

    df["stratum_switcher"] = df["hh_id_parent"].isin(switcher_parents).astype(np.int8)
    n_rows_flagged = df["stratum_switcher"].sum()
    logger.info(f"Rows flagged stratum_switcher=1 : {n_rows_flagged:,}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — TAG SINGLE-WAVE HOUSEHOLDS
# ─────────────────────────────────────────────────────────────────────────────

def _tag_single_wave(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Households present in 2011 only (no corresponding 2015 row).
    ~245 such households. Their 2011 rows carry valid FCS and ARE retained
    in the pooled design (complete-case on target, single wave is fine for
    fold-1 training). Flagged for downstream use in balanced-panel lens.
    """
    df = df.copy()

    parents_2011 = set(df.loc[df["survey_year"] == 2011, "hh_id_parent"])
    parents_2015 = set(df.loc[df["survey_year"] == 2015, "hh_id_parent"])

    only_in_2011 = parents_2011 - parents_2015
    only_in_2015 = parents_2015 - parents_2011  # should be ~0

    logger.info(f"Parent IDs in 2011 only (single-wave) : {len(only_in_2011):,}")
    logger.info(
        f"Parent IDs in 2015 only (no 2011 row)  : {len(only_in_2015):,} "
        f"[expected ~0 after FtF exclusion]"
    )

    df["single_wave_2011"] = (
        (df["survey_year"] == 2011) & df["hh_id_parent"].isin(only_in_2011)
    ).astype(np.int8)

    logger.info(f"Rows flagged single_wave_2011=1 : {df['single_wave_2011'].sum():,}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(
    xlsx_path: str | Path,
    out_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Run the full BIHS cleaning pipeline.

    Parameters
    ----------
    xlsx_path : str | Path
        Path to the raw BIHS household XLSX.
    out_dir : str | Path | None
        If provided, writes bihs_clean.parquet + audit_summary.json +
        cleaning_audit.log to this directory. Created if absent.
        Pass None to suppress file output (useful when importing).

    Returns
    -------
    df_clean : pd.DataFrame
        Cleaned frame ready for EDA / feature engineering.
    audit : dict
        Key statistics for downstream reference (shape, class counts, flags).
    """
    xlsx_path = Path(xlsx_path)
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / f"bihs_cleaning_audit_{ts}.log"
    else:
        log_path = Path(f"bihs_cleaning_audit_{ts}.log")

    log  = _build_logger(log_path)
    sep  = "═" * 60

    log.info(sep)
    log.info("BIHS Household Panel — Primary Cleaning Pipeline")
    log.info(f"Timestamp  : {ts}")
    log.info(f"Input file : {xlsx_path}")
    if out_dir:
        log.info(f"Output dir : {out_dir}")
    log.info(sep)

    df = _load_raw(xlsx_path, log)

    raw_shape = df.shape
    log.info(sep)

    df = _drop_ftf_rows(df, log)          ; log.info(sep)
    df = _drop_leakage_cols(df, log)      ; log.info(sep)
    df = _drop_dead_cols(df, log)         ; log.info(sep)
    df = _handle_destabilised_cols(df, log) ; log.info(sep)
    df = _derive_id_fields(df, log)       ; log.info(sep)
    df = _derive_targets(df, log)         ; log.info(sep)
    df = _tag_stratum_switchers(df, log)  ; log.info(sep)
    df = _tag_single_wave(df, log)        ; log.info(sep)

    log.info(f"CLEAN FRAME : {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    log.info(f"Columns ({df.shape[1]}):")
    for col in df.columns:
        log.info(f"    {col}")
    log.info(sep)

    # ── Audit summary dict ───────────────────────────────────────────────────
    class_dist = {}
    for (yr, cls), n in df.groupby(["survey_year", "fcs_class"]).size().items():
        class_dist[f"{yr}_{cls}"] = int(n)

    audit = {
        "timestamp"          : ts,
        "input_file"         : str(xlsx_path),
        "raw_shape"          : list(raw_shape),
        "clean_shape"        : list(df.shape),
        "rows_dropped_ftf"   : int(raw_shape[0] - df.shape[0]),
        "cols_dropped"       : {
            "leakage_dd"     : len([c for c in DD_LEAKAGE_COLS]),
            "dead"           : len(DEAD_COLS),
            "destabilised"   : len(DESTABILISED_ASSET_COLS),
        },
        "fcs_class_dist"     : class_dist,
        "stratum_switchers"  : {
            "n_parent_ids"   : int(df.groupby("hh_id_parent")["hh_type"]
                                   .nunique().gt(1).sum()),
            "n_rows_flagged" : int(df["stratum_switcher"].sum()),
        },
        "single_wave_2011"   : int(df["single_wave_2011"].sum()),
        "hh_continuity_dist" : df["hh_continuity"].value_counts().to_dict(),
    }

    # ── Save outputs ─────────────────────────────────────────────────────────
    if out_dir is not None:
        csv_path = out_dir / "bihs_clean.csv"
        df.to_csv(csv_path, index=False)
        log.info(f"Saved clean data    → {csv_path}")

        audit_path = out_dir / f"audit_summary_{ts}.json"
        with open(audit_path, "w") as f:
            json.dump(audit, f, indent=2)
        log.info(f"Saved audit summary → {audit_path}")

    log.info("Pipeline complete.")
    return df, audit


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BIHS Primary Cleaning Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data", type=str,
        default="/mnt/project/BIHS_household_2011_15.xlsx",
        help="Path to raw BIHS XLSX",
    )
    parser.add_argument(
        "--out", type=str,
        default="/mnt/user-data/outputs/bihs_clean/",
        help="Output directory (created if absent)",
    )
    args = parser.parse_args()

    df_clean, audit = load_and_clean(args.data, args.out)
    print(f"\n{'─'*50}")
    print(f"Clean frame : {df_clean.shape[0]:,} rows × {df_clean.shape[1]:,} columns")
    print(f"FCS classes : {audit['fcs_class_dist']}")
    print(f"{'─'*50}\n")
