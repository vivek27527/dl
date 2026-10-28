"""Generate comprehensive dataset and severity classification tables for the 10 MVTec categories."""
from __future__ import annotations

from pathlib import Path
import cv2
import pandas as pd

from .config import (
    CATEGORIES,
    OUT_DIR,
    REPORT_DIR,
    SEVERITY_CLASSES,
    TEXTURE_CATEGORIES,
    get_data_type,
)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a clean GitHub-Flavored Markdown table without external dependencies."""
    cols = [str(c) for c in df.columns]
    col_widths = {c: len(str(c)) for c in cols}
    data_rows = []
    for _, row in df.iterrows():
        r = [str(row[c]) for c in df.columns]
        for c, val in zip(cols, r):
            col_widths[c] = max(col_widths[c], len(val))
        data_rows.append(r)

    header = "| " + " | ".join(c.ljust(col_widths[c]) for c in cols) + " |"
    separator = "| " + " | ".join("-" * max(col_widths[c], 3) for c in cols) + " |"
    rows_str = [
        "| " + " | ".join(val.ljust(col_widths[c]) for c, val in zip(cols, r)) + " |"
        for r in data_rows
    ]
    return "\n".join([header, separator] + rows_str)


def safe_save_csv(df: pd.DataFrame, target_path: Path) -> Path:
    """Save DataFrame to CSV with graceful fallback if the target file is locked by Excel/viewer."""
    try:
        df.to_csv(target_path, index=False)
        return target_path
    except PermissionError:
        alt_path = target_path.parent / f"{target_path.stem}_small{target_path.suffix}"
        df.to_csv(alt_path, index=False)
        print(f"[Notice] '{target_path.name}' is currently open in another app. Saved to '{alt_path.name}'.")
        return alt_path


def generate_master_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate overall summary table across all 10 categories with datatypes and severity counts."""
    rows = []
    for cat in CATEGORIES:
        d = df[df.category == cat]
        if d.empty:
            continue
        data_type = get_data_type(cat)
        sample = cv2.imread(d.path.iloc[0], cv2.IMREAD_UNCHANGED)
        shape = tuple(sample.shape) if sample is not None else (128, 128, 3)

        good_count = int((d.label == 0).sum())
        defective_df = d[d.label == 1]
        sev_counts = defective_df.severity.value_counts()

        low_cnt = int(sev_counts.get("low", 0))
        med_cnt = int(sev_counts.get("medium", 0))
        high_cnt = int(sev_counts.get("high", 0))

        rows.append(
            {
                "Category": cat,
                "Data_Type": data_type,
                "Image_Resolution": f"{shape[0]}x{shape[1]}",
                "Total_Images": len(d),
                "Train_Good": int(((d.split == "train") & (d.label == 0)).sum()),
                "Test_Good": int(((d.split == "test") & (d.label == 0)).sum()),
                "No_Defect (Good)": good_count,
                "Low_Defect (<1%)": low_cnt,
                "Medium_Defect (1-5%)": med_cnt,
                "High_Defect (>5%)": high_cnt,
                "Total_Defective": len(defective_df),
                "Defect_Types": int(defective_df.defect_type.nunique()),
            }
        )
    return pd.DataFrame(rows)


def generate_per_category_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate a separate, detailed defect severity table for each of the 10 categories."""
    tables: dict[str, pd.DataFrame] = {}
    for cat in CATEGORIES:
        d = df[df.category == cat]
        if d.empty:
            continue
        data_type = get_data_type(cat)

        # Pivot by defect_type and severity
        table = (
            d.pivot_table(
                index="defect_type",
                columns="severity",
                values="path",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(columns=SEVERITY_CLASSES, fill_value=0)
        )

        table.rename(
            columns={
                "none": "No Defect",
                "low": "Low Defect",
                "medium": "Medium Defect",
                "high": "High Defect",
            },
            inplace=True,
        )

        table["Total Samples"] = table.sum(axis=1)

        # Calculate average defect area percentage
        avg_area = (
            d.groupby("defect_type")["defect_area"].mean() * 100
        ).round(2)
        table["Avg Defect Area (%)"] = avg_area

        # Add data type column
        table.insert(0, "Data Type", data_type)
        table = table.reset_index().rename(columns={"defect_type": "Defect Type"})
        tables[cat] = table

    return tables


def save_reports(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Save all reports to CSV, Excel, and format as Markdown tables."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df = generate_master_summary(df)
    safe_save_csv(summary_df, OUT_DIR / "category_summary.csv")
    safe_save_csv(summary_df, OUT_DIR / "category_summary_small.csv")

    tables = generate_per_category_tables(df)

    # Save individual CSVs for all 10 categories
    for cat, table in tables.items():
        safe_save_csv(table, REPORT_DIR / f"{cat}_severity_table.csv")

    # Save Excel workbook
    xlsx_path = OUT_DIR / "per_category_severity_tables.xlsx"
    xlsx_saved = None
    for target in [xlsx_path, OUT_DIR / "per_category_severity_tables_small.xlsx"]:
        try:
            with pd.ExcelWriter(target, engine="openpyxl") as writer:
                summary_df.to_excel(writer, sheet_name="Master_Summary", index=False)
                for cat, table in tables.items():
                    sheet_name = cat[:31]
                    table.to_excel(writer, sheet_name=sheet_name, index=False)
            xlsx_saved = target
            break
        except PermissionError:
            continue

    # Generate Markdown representation using our pure Python markdown renderer
    md_lines = ["# 10 Dataset Categories & Severity Classification Tables\n\n"]
    md_lines.append("## Master Category & Data Type Summary\n\n")
    md_lines.append(df_to_markdown(summary_df))
    md_lines.append("\n\n---\n\n## Separate Tables for Each of the 10 Categories\n\n")

    for cat, table in tables.items():
        data_type = get_data_type(cat)
        md_lines.append(f"### Category: `{cat}` (Data Type: **{data_type}**)\n\n")
        md_lines.append(df_to_markdown(table))
        md_lines.append("\n\n")

    md_content = "".join(md_lines)
    (OUT_DIR / "per_category_severity_tables.md").write_text(md_content, encoding="utf-8")

    if verbose:
        print("\n" + "=" * 80)
        print("MASTER SUMMARY: 10 CATEGORIES & DATA TYPES")
        print("=" * 80)
        print(summary_df.to_string(index=False))
        print("\n" + "=" * 80)
        print("SEPARATE SEVERITY TABLES FOR EACH OF THE 10 CATEGORIES")
        print("=" * 80)
        for cat, table in tables.items():
            print(f"\n--- Category: {cat.upper()} (Data Type: {get_data_type(cat)}) ---")
            print(table.to_string(index=False))
        print(f"\nReports saved successfully to:")
        print(f" - CSV directory: {REPORT_DIR}/")
        if xlsx_saved:
            print(f" - Excel workbook: {xlsx_saved}")
        print(f" - Markdown tables: {OUT_DIR / 'per_category_severity_tables.md'}")

    return summary_df, tables
