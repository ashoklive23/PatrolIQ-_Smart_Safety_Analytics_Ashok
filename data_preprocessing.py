"""
PatrolIQ - Data Preprocessing Pipeline
=======================================
Samples 500,000 recent crime records from the full Chicago Crime dataset,
performs comprehensive data cleaning, feature engineering, and saves
processed data for downstream ML and dashboard usage.
"""

import pandas as pd
import numpy as np
import os
import time
import warnings

warnings.filterwarnings("ignore")

# ─── Configuration ────────────────────────────────────────────────────────────
RAW_DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "Crimes_-_2001_to_Present_20260211.csv",
)
PROCESSED_DATA_PATH = os.path.join(os.path.dirname(__file__), "data")
SAMPLE_SIZE = 500_000
RANDOM_STATE = 42

# Crime severity mapping (higher = more severe)
CRIME_SEVERITY = {
    "HOMICIDE": 10, "CRIM SEXUAL ASSAULT": 9, "KIDNAPPING": 9,
    "ARSON": 8, "ROBBERY": 8, "ASSAULT": 7, "BATTERY": 7,
    "WEAPONS VIOLATION": 7, "HUMAN TRAFFICKING": 9,
    "STALKING": 6, "INTIMIDATION": 6, "SEX OFFENSE": 7,
    "BURGLARY": 6, "MOTOR VEHICLE THEFT": 6,
    "OFFENSE INVOLVING CHILDREN": 7, "CRIMINAL SEXUAL ASSAULT": 9,
    "NARCOTICS": 5, "THEFT": 5, "CRIMINAL DAMAGE": 5,
    "DECEPTIVE PRACTICE": 4, "CRIMINAL TRESPASS": 4,
    "PUBLIC PEACE VIOLATION": 4, "INTERFERENCE WITH PUBLIC OFFICER": 4,
    "PROSTITUTION": 4, "OBSCENITY": 3, "GAMBLING": 3,
    "LIQUOR LAW VIOLATION": 3, "OTHER OFFENSE": 3,
    "OTHER NARCOTIC VIOLATION": 5, "NON-CRIMINAL": 1,
    "NON - CRIMINAL": 1, "RITUALISM": 2,
    "CONCEALED CARRY LICENSE VIOLATION": 3,
    "PUBLIC INDECENCY": 3, "NON-CRIMINAL (SUBJECT SPECIFIED)": 1,
}


def load_and_sample(path: str = RAW_DATA_PATH, n: int = SAMPLE_SIZE) -> pd.DataFrame:
    """Load raw CSV and sample `n` most recent records."""
    print(f"[1/5] Loading dataset from: {path}")
    start = time.time()

    # Read only needed columns to save memory
    usecols = [
        "ID", "Case Number", "Date", "Block", "IUCR", "Primary Type",
        "Description", "Location Description", "Arrest", "Domestic",
        "Beat", "District", "Ward", "Community Area", "FBI Code",
        "X Coordinate", "Y Coordinate", "Year", "Latitude", "Longitude",
    ]

    # Read in chunks to handle large file
    chunks = []
    chunk_size = 500_000
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size,
                             low_memory=False):
        chunks.append(chunk)
        print(f"      Loaded chunk {len(chunks)}: {len(chunk):,} rows "
              f"(total so far: {sum(len(c) for c in chunks):,})")

    df = pd.concat(chunks, ignore_index=True)
    elapsed = time.time() - start
    print(f"      Full dataset loaded: {len(df):,} rows in {elapsed:.1f}s")

    # Parse dates for sorting
    print("[2/5] Parsing dates and sampling recent records...")
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=False)

    # Sort by date descending and take most recent n records
    df = df.sort_values("Date", ascending=False).head(n).reset_index(drop=True)
    print(f"      Sampled {len(df):,} most recent records")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Comprehensive data cleaning."""
    print("[3/5] Cleaning data...")
    initial = len(df)

    # Drop rows with missing lat/lon (critical for geographic analysis)
    df = df.dropna(subset=["Latitude", "Longitude"])
    print(f"      Dropped {initial - len(df):,} rows with missing coordinates")

    # Fill missing values for less critical columns
    df["Ward"] = df["Ward"].fillna(0).astype(int)
    df["Community Area"] = df["Community Area"].fillna(0).astype(int)
    df["District"] = df["District"].fillna(0).astype(float).astype(int)
    df["Location Description"] = df["Location Description"].fillna("UNKNOWN")

    # Boolean columns
    df["Arrest"] = df["Arrest"].astype(bool)
    df["Domestic"] = df["Domestic"].astype(bool)

    # Remove geographic outliers (must be within Chicago bounds)
    lat_mask = (df["Latitude"] >= 41.6) & (df["Latitude"] <= 42.1)
    lon_mask = (df["Longitude"] >= -87.95) & (df["Longitude"] <= -87.5)
    outliers = ~(lat_mask & lon_mask)
    df = df[~outliers]
    print(f"      Removed {outliers.sum():,} geographic outliers")

    print(f"      Clean dataset size: {len(df):,}")
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal, geographic, and derived features."""
    print("[4/5] Engineering features...")

    # ─── Temporal Features ────────────────────────────────────────────
    df["Hour"] = df["Date"].dt.hour
    df["Day_of_Week"] = df["Date"].dt.day_name()
    df["Day_of_Week_Num"] = df["Date"].dt.dayofweek  # 0=Monday
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.month_name()
    df["Is_Weekend"] = df["Day_of_Week_Num"].isin([5, 6])

    # Season
    season_map = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Fall", 10: "Fall", 11: "Fall",
    }
    df["Season"] = df["Month"].map(season_map)

    # Time of day bins
    bins = [0, 6, 12, 18, 24]
    labels = ["Late Night", "Morning", "Afternoon", "Evening"]
    df["Time_Period"] = pd.cut(df["Hour"], bins=bins, labels=labels,
                               right=False, include_lowest=True)

    # ─── Crime Severity ──────────────────────────────────────────────
    df["Crime_Severity_Score"] = df["Primary Type"].map(CRIME_SEVERITY).fillna(3)

    # ─── Geographic Binning ──────────────────────────────────────────
    df["Lat_Bin"] = pd.cut(df["Latitude"], bins=20, labels=False)
    df["Lon_Bin"] = pd.cut(df["Longitude"], bins=20, labels=False)

    print(f"      Created {len(df.columns) - 20} engineered features")
    return df


def save_processed(df: pd.DataFrame, output_dir: str = PROCESSED_DATA_PATH):
    """Save processed data."""
    print("[5/5] Saving processed data...")
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "chicago_crimes_processed.csv")
    df.to_csv(filepath, index=False)
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"      Saved to: {filepath} ({size_mb:.1f} MB)")

    # Save summary statistics
    summary_path = os.path.join(output_dir, "data_summary.txt")
    with open(summary_path, "w") as f:
        f.write("PatrolIQ - Data Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total Records: {len(df):,}\n")
        f.write(f"Date Range: {df['Date'].min()} to {df['Date'].max()}\n")
        f.write(f"Crime Types: {df['Primary Type'].nunique()}\n")
        f.write(f"Districts: {df['District'].nunique()}\n")
        f.write(f"Missing Values:\n{df.isnull().sum().to_string()}\n\n")
        f.write(f"\nColumn Types:\n{df.dtypes.to_string()}\n")
    print(f"      Summary saved to: {summary_path}")
    return filepath


def run_pipeline():
    """Execute the full preprocessing pipeline."""
    print("=" * 60)
    print("PatrolIQ - Data Preprocessing Pipeline")
    print("=" * 60)
    start = time.time()

    df = load_and_sample()
    df = clean_data(df)
    df = engineer_features(df)
    filepath = save_processed(df)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {elapsed:.1f}s")
    print(f"Output: {filepath}")
    print(f"Records: {len(df):,} | Features: {len(df.columns)}")
    print(f"{'=' * 60}")
    return df


if __name__ == "__main__":
    run_pipeline()
