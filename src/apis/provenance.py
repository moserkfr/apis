"""Stage 2c of Apis: where every number comes from.

layers.toml describes each data layer (source, license, date, method,
limitations). This script checks that description against the real files:
1. every required field is filled in
2. every raw file exists, and its SHA-256 fingerprint is recorded
   (the flood has no raw download: Earth Engine did the pixel work, so we
   fingerprint the result it sent back, the earliest copy we hold)
3. every column in the data belongs to exactly one documented layer
Then it writes data/processed/layers.parquet for apps to read.
"""

import argparse
import hashlib
import tomllib
from pathlib import Path

import pandas as pd

LAYERS_FILE = Path(__file__).with_name("layers.toml")
DATA_FILES = [
    Path("data/processed/kerala_res7_population_2018.parquet"),  # also holds the grid columns
    Path("data/processed/kerala_res7_flood_2018-08-21.parquet"),
    Path("data/processed/kerala_hospitals.parquet"),
]
KEY = "hex_id"  # joins the layers together, so it belongs to none of them
REQUIRED = [
    "layer_id", "name", "stored_in", "columns", "units", "source", "url", "license", "attribution",
    "data_date", "retrieved_on", "method", "limitations", "raw_file",
]


def load_layers() -> list[dict]:
    layers = tomllib.loads(LAYERS_FILE.read_text(encoding="utf-8"))["layer"]
    for layer in layers:
        missing = [field for field in REQUIRED if not layer.get(field)]
        if missing:
            raise ValueError(f"Layer {layer.get('layer_id', '?')}: missing {missing}")
    return layers


def fingerprint(path: Path) -> str:
    """SHA-256 of a file: changes completely if even one byte changes."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_columns(layers: list[dict], data_files: list[Path]) -> None:
    documented = [column for layer in layers for column in layer["columns"]]
    repeated = {column for column in documented if documented.count(column) > 1}
    actual = {column for path in data_files for column in pd.read_parquet(path).columns} - {KEY}
    problems = {
        "claimed by two layers": repeated,
        "in the data but not documented": actual - set(documented),
        "documented but not in the data": set(documented) - actual,
    }
    found = {what: sorted(columns) for what, columns in problems.items() if columns}
    if found:
        raise ValueError(f"Columns do not match layers.toml: {found}")
    print(f"Columns: all {len(actual)} documented")


def main() -> None:
    p = argparse.ArgumentParser(description="Check and export the provenance table.")
    p.add_argument("--data", type=Path, nargs="+", default=DATA_FILES)
    p.add_argument("--out", type=Path, default=Path("data/processed/layers.parquet"))
    a = p.parse_args()

    layers = load_layers()
    check_columns(layers, a.data)
    for layer in layers:
        layer["raw_sha256"] = fingerprint(Path(layer["raw_file"]))
        print(f"{layer['layer_id']:17} {layer['data_date']:11} {layer['license']:42} "
              f"sha256 {layer['raw_sha256'][:12]}…")
    pd.DataFrame(layers).to_parquet(a.out, index=False)
    print(f"Saved {a.out} ({len(layers)} layers)")


if __name__ == "__main__":
    main()
