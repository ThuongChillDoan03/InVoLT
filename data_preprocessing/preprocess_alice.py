from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
YEARS = range(2015, 2023)
MISSING_THRESHOLD_PERCENT = 0.5
MAX_GAP = 9  # samples at five-minute resolution
SMALL_END = pd.Timestamp("2017-07-10 12:00:00")
LARGE_START = pd.Timestamp("2017-07-13 00:00:00")
EXPECTED = {
    "alice_small": (265_376, 1, 1),  # rows, missing cells, longest gap
    "alice_large": (566_679, 683, 9),
}


def require(condition: bool, message: str) -> None:
    """Fail explicitly if the input does not match the published protocol."""
    if not condition:
        raise ValueError(message)


def merge_yearly_data(raw_dir: Path) -> pd.DataFrame:
    """Merge annual files and retain common Active Power columns in source order."""
    files = [raw_dir / f"Alice_Springs_{year}.csv" for year in YEARS]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing annual CSV files:\n" + "\n".join(missing))

    headers = [pd.read_csv(path, nrows=0).columns.tolist() for path in files]
    common = set.intersection(*(set(header) for header in headers))
    require("timestamp" in common, "All annual files must have a timestamp column.")
    columns = [c for c in headers[0] if c in common and c.endswith("_Active_Power")]
    require(len(columns) == 49, f"Expected 49 Active Power columns; found {len(columns)}.")

    frames = []
    for path in files:
        frame = pd.read_csv(path, usecols=["timestamp", *columns])
        frame = frame[["timestamp", *columns]]
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
        require(not frame["timestamp"].isna().any(), f"Missing timestamp in {path.name}.")
        frames.append(frame)
        print(f"Loaded {path.name}: {len(frame):,} rows")


    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("timestamp", kind="quicksort").reset_index(drop=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset="timestamp", keep="first")
    merged = merged.sort_values("timestamp", kind="quicksort").reset_index(drop=True)
    require(before == 834_765 and len(merged) == 832_749,
            f"Unexpected merge counts: {before:,} before / {len(merged):,} after deduplication.")
    require(merged["timestamp"].iloc[0] == pd.Timestamp("2015-01-01 00:00:00")
            and merged["timestamp"].iloc[-1] == pd.Timestamp("2023-01-01 23:55:00"),
            "Unexpected merged time range.")
    print(f"Merged: {before:,} -> {len(merged):,} rows; {before-len(merged):,} duplicates removed")
    return merged


def select_active_power(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's missing-rate filter (< 0.5%, rounded to 4 decimals)."""
    columns = [c for c in data.columns if c.endswith("_Active_Power")]
    missing_pct = (data[columns].isna().sum() / len(data) * 100).round(4)
    selected = missing_pct[missing_pct < MISSING_THRESHOLD_PERCENT].index.tolist()
    require(len(selected) == 25, f"Expected 25 retained features; found {len(selected)}.")
    print(f"Active Power features: {len(columns)} -> {len(selected)}")
    return data.loc[:, ["timestamp", *selected]].copy()


def split_datasets(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Exclude the 60-hour discontinuity; use names consistent with the paper."""
    return {
        "alice_small": data.loc[data["timestamp"] <= SMALL_END].reset_index(drop=True),
        "alice_large": data.loc[data["timestamp"] >= LARGE_START].reset_index(drop=True),
    }


def longest_missing_gap(values: pd.DataFrame) -> int:
    """Return the longest contiguous run of missing samples in any feature."""
    longest = 0
    for column in values.columns:
        mask = values[column].isna().to_numpy()
        padded = np.concatenate(([False], mask, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        if starts.size:
            longest = max(longest, int((ends - starts).max()))
    return longest


def split_boundaries(n: int) -> list[tuple[int, int]]:
    """Use exactly the integer split convention of the original data loader."""
    n_train = int(n * 0.7)
    n_test = int(n * 0.2)
    n_val = n - n_train - n_test
    return [(0, n_train), (n_train, n_train + n_val), (n_train + n_val, n)]


def interpolate_by_split(data: pd.DataFrame, max_gap: int = MAX_GAP) -> pd.DataFrame:
    """Linear interpolation within each split, matching the original notebook."""
    data = data.copy().reset_index(drop=True)
    columns = data.columns.drop("timestamp")
    data[columns] = data[columns].apply(pd.to_numeric, errors="coerce")
    gap = longest_missing_gap(data[columns])
    require(gap <= max_gap, f"Missing run of {gap} samples exceeds limit {max_gap}.")

    parts = []
    for start, end in split_boundaries(len(data)):
        part = data.iloc[start:end].copy()
        part[columns] = part[columns].interpolate(
            method="linear", axis=0, limit=max_gap, limit_direction="both"
        )
        parts.append(part)

    filled = pd.concat(parts, ignore_index=True)
    require(np.isfinite(filled[columns].to_numpy(dtype=np.float64)).all(),
            "NaN or infinite values remain after interpolation.")
    return filled


def validate_dataset(name: str, data: pd.DataFrame) -> None:
    """Compare pre-interpolation dimensions and gaps with recorded notebook outputs."""
    expected_rows, expected_missing, expected_gap = EXPECTED[name]
    require(data.shape == (expected_rows, 26), f"{name}: unexpected shape {data.shape}.")
    dates = data["timestamp"]
    require(dates.is_unique and dates.is_monotonic_increasing, f"{name}: invalid timestamp order.")
    if name == "alice_small":
        require(dates.iloc[-1] == SMALL_END, f"{name}: unexpected final timestamp.")
    else:
        require(dates.iloc[0] == LARGE_START, f"{name}: unexpected initial timestamp.")
    values = data.drop(columns="timestamp").apply(pd.to_numeric, errors="coerce")
    missing = int(values.isna().sum().sum())
    gap = longest_missing_gap(values)
    require(missing == expected_missing and gap == expected_gap,
            f"{name}: unexpected missing statistics ({missing} cells, {gap} samples).")
    print(f"{name}: {expected_rows:,} rows, 25 variables; {missing} missing cells; "
          f"longest missing run = {gap * 5} minutes")


def preprocess(raw_dir: Path, output_dir: Path, overwrite: bool = False) -> None:
    """Run the complete pipeline and export model-ready CSV files."""
    output_paths = {name: output_dir / f"{name}.csv" for name in EXPECTED}
    for path in output_paths.values():
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")

    datasets = split_datasets(select_active_power(merge_yearly_data(raw_dir)))
    results = {}
    for name, dataset in datasets.items():
        validate_dataset(name, dataset)
        filled = interpolate_by_split(dataset)
        results[name] = filled.rename(columns={"timestamp": "date"})

    # Validate both datasets before writing either output.
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        path = output_paths[name]
        frame.to_csv(path, index=False)
        sizes = [end - start for start, end in split_boundaries(len(frame))]
        print(f"Saved {path}: shape={frame.shape}, train/val/test={sizes}, missing=0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data Alice",
                        help="Directory containing the eight original annual CSV files.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "alice_data",
                        help="Destination directory for model-ready CSV files.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output CSVs.")
    args = parser.parse_args()
    preprocess(args.raw_dir, args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
