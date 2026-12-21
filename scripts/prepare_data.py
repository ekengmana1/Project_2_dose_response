"""Filter the raw file to the drugs in io.DRUGS and write the data summary table."""

from pathlib import Path

from drc import io

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    interim = ROOT / "data" / "interim"
    io.filter_raw(ROOT / "data" / "raw" / io.RAW_FILE, interim)
    wells, controls = io.load_wells(interim), io.load_controls(interim)
    per_curve = wells.groupby(["drug", "cell_line"]).agg(
        wells=("intensity", "size"), doses=("conc_um", "nunique"), plates=("plate", "nunique"))
    s = wells.groupby("drug").agg(
        wells=("intensity", "size"), cell_lines=("cell_line", "nunique"),
        plates=("plate", "nunique"), min_dose_um=("conc_um", "min"),
        max_dose_um=("conc_um", "max"))
    s = s.join(per_curve.groupby("drug").median().add_prefix("median_").add_suffix("_per_line"))
    n = controls.groupby(["plate", "tag"]).size().unstack()
    print(s.T.to_string())
    print("\ncontrol wells per plate\n", n.describe().loc[["count", "min", "50%", "max"]])
    s.to_csv(ROOT / "results" / "tables" / "data_summary.csv")
