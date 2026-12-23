"""Stage 5 of Apis: one database file that answers "what do we know about this hex?"

Builds data/apis.duckdb with three tables:
- cells:     one row per hex, every hex layer's columns side by side
- hospitals: one row per hospital, with the hex it is in
- layers:    one row per layer: source, license, date, method, limitations

    python -m apis.store               build the store and check it
    python -m apis.store --hex HEX_ID  show one hex, with a source for every value
"""

import argparse
import os
from pathlib import Path

import duckdb

from apis.provenance import DATA_FILES

GRID = Path("data/processed/kerala_res7_grid.parquet")
LAYERS = Path("data/processed/layers.parquet")
STORE = Path("data/apis.duckdb")


def build(con: duckdb.DuckDBPyConnection) -> None:
    population, flood, hospitals = DATA_FILES
    con.execute(f"""
        CREATE TABLE cells AS
        SELECT * FROM '{population}' JOIN '{flood}' USING (hex_id)
        ORDER BY hex_id
    """)
    con.execute("ALTER TABLE cells ADD PRIMARY KEY (hex_id)")  # fails if a hex appears twice
    con.execute(f"CREATE TABLE hospitals AS SELECT * FROM '{hospitals}'")
    con.execute(f"CREATE TABLE layers AS SELECT * FROM '{LAYERS}'")


def check(con: duckdb.DuckDBPyConnection) -> None:
    def one(sql: str):
        return con.execute(sql).fetchone()[0]

    # 1. The join lost no hexes (e.g. a flood file made with --limit would)
    in_grid, in_store = one(f"SELECT count(*) FROM '{GRID}'"), one("SELECT count(*) FROM cells")
    if in_grid != in_store:
        raise ValueError(f"The grid has {in_grid} hexes but the store has {in_store}")

    # 2. Missing values are NULL, never NaN: DuckDB ranks NaN above every number,
    #    so "flooded_frac >= 0.2" would count unknown hexes as flooded
    kinds = con.execute("SELECT column_name, column_type FROM (DESCRIBE cells)").fetchall()
    for column, kind in kinds:
        if kind == "DOUBLE" and one(f"SELECT count(*) FROM cells WHERE isnan({column})"):
            raise ValueError(f"{column} contains NaN; it should be NULL")

    # 3. Every column in both tables has a source
    for table in ("cells", "hospitals"):
        documented = one(f"""
            SELECT list_sort(flatten(list(columns))) FROM layers WHERE stored_in = '{table}'
        """)
        actual = {c for (c, *_) in con.execute(f"DESCRIBE {table}").fetchall()} - {"hex_id"}
        if documented != sorted(actual):
            raise ValueError(f"{table} and layers differ: run `python -m apis.provenance` first")

    # 4. Every hospital sits in a hex we have
    lost = one("SELECT count(*) FROM hospitals WHERE hex_id NOT IN (SELECT hex_id FROM cells)")
    if lost:
        raise ValueError(f"{lost} hospitals are outside the grid")

    people, unknown = con.execute("""
        SELECT sum(pop_in_region), count(*) FILTER (flooded_frac IS NULL) FROM cells
    """).fetchone()
    hospitals = one("SELECT count(*) FROM hospitals")
    print(f"Hexes: {in_store:,} (same as the grid)   hospitals: {hospitals:,}")
    print(f"People in region: {people:,.0f}   flood unknown: {unknown:,} hexes")


def show(con: duckdb.DuckDBPyConnection, hex_id: str) -> None:
    """Print every value we hold for one hex, grouped by where it came from."""
    result = con.execute("SELECT * FROM cells WHERE hex_id = ?", [hex_id])
    names = [column[0] for column in result.description]
    row = result.fetchone()
    if row is None:
        raise SystemExit(f"{hex_id} is not in the store")
    values = dict(zip(names, row))
    layers = con.execute("""
        SELECT name, columns, license, data_date FROM layers WHERE stored_in = 'cells'
    """).fetchall()
    print(f"Hex {hex_id}")
    for name, columns, license_, date in layers:
        print(f"\n  {name}  [{date}, {license_}]")
        for column in columns:
            value = values[column]
            if value is None:
                value = "unknown"
            elif isinstance(value, float):
                value = f"{value:,.2f}"
            print(f"    {column:16} {value}")

    name, license_, date = con.execute(
        "SELECT name, license, data_date FROM layers WHERE stored_in = 'hospitals'").fetchone()
    print(f"\n  {name}  [{date}, {license_}]")
    inside = con.execute(
        "SELECT name, kind, osm_id FROM hospitals WHERE hex_id = ? ORDER BY name", [hex_id]
    ).fetchall()
    for hospital, kind, osm_id in inside or [("none mapped", "", "")]:
        print(f"    {hospital or 'unnamed'}  {kind}  {osm_id}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build the Apis store, or look up one hex.")
    p.add_argument("--hex", help="show this hex instead of building")
    a = p.parse_args()

    if a.hex:
        with duckdb.connect(STORE, read_only=True) as con:
            show(con, a.hex)
        return

    # Build under a temporary name, so a failed check never replaces a good store
    draft = STORE.with_suffix(".tmp")
    draft.unlink(missing_ok=True)
    with duckdb.connect(draft) as con:
        build(con)
        check(con)
    os.replace(draft, STORE)
    print(f"Saved {STORE} ({STORE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
