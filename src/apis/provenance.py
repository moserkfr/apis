"""Stage 2c of Apis: where every number comes from.

layers.toml describes each data layer (source, license, date, method,
limitations). This script checks that description against the real files:
1. every required field is filled in
2. every raw file exists, and its SHA-256 fingerprint is recorded
3. every column in the data belongs to exactly one documented layer
Then it writes data/processed/layers.parquet for apps to read.
"""

import argparse
import hashlib
import tomllib
from pathlib import Path

import pandas as pd

LAYERS_FILE = Path(__file__).with_name("layers.toml")
KEY = "hex_id"  # joins the layers together, so it belongs to none of them
REQUIRED = [
    "layer_id", "name", "columns", "units", "source", "url", "license", "attribution",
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


def check_columns(layers: list[dict], data_path: Path) -> None:
    documented = [column for layer in layers for column in layer["columns"]]
    repeated = {column for column in documented if documented.count(column) > 1}
    actual = set(pd.read_parquet(data_path).columns) - {KEY}
    problems = {
        "claimed by two layers": repeated,
        "in the data but not documented": actual - set(documented),
        "documented but not in the data": set(documented) - actual,
    }
    found = {what: sorted(columns) for what, columns in problems.items() if columns}
    if found:
        raise ValueError(f"{data_path}: {found}")
    print(f"Columns: all {len(actual)} documented")


def main() -> None:
    p = argparse.ArgumentParser(description="Check and export the provenance table.")
    p.add_argument("--data", type=Path,
                   default=Path("data/processed/kerala_res7_population_2018.parquet"))
    p.add_argument("--out", type=Path, default=Path("data/processed/layers.parquet"))
    a = p.parse_args()

    layers = load_layers()
    check_columns(layers, a.data)
    for layer in layers:
        layer["raw_sha256"] = fingerprint(Path(layer["raw_file"]))
        print(f"{layer['layer_id']:17} {layer['data_date']:11} {layer['license']:27} "
              f"sha256 {layer['raw_sha256'][:12]}…")
    pd.DataFrame(layers).to_parquet(a.out, index=False)
    print(f"Saved {a.out} ({len(layers)} layers)")


if __name__ == "__main__":
    main()
