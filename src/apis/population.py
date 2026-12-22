"""Stage 2 of Apis: population per hex from WorldPop (100 m pixels).

For every res-7 cell of the Stage 1 grid:
- pop_total:     everyone living in the cell (across state borders too)
- pop_in_region: only people whose pixel centre lies inside the region
- n_pixels:      how many valid WorldPop pixels fell in the cell

Method: each pixel's people go to the cell its centre falls in.
With ~500 pixels per cell, this is accurate and much simpler than
splitting pixels by area.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from h3.api import basic_int as h3i
from rasterio.windows import from_bounds

from apis.grid import load_region

# A cell is ~2.5 km wide, so widen the read window by ~5 km (0.05°):
# edge cells sticking out of the region's rectangle still get all their pixels.
BUFFER_DEG = 0.05


def read_pixels(tif_path: Path, geom):
    """Read only the region's rectangle (+ buffer) and return valid pixel centres and values."""
    minx, miny, maxx, maxy = geom.bounds
    with rasterio.open(tif_path) as src:
        window = from_bounds(
            minx - BUFFER_DEG, miny - BUFFER_DEG, maxx + BUFFER_DEG, maxy + BUFFER_DEG,
            transform=src.transform,
        ).round_offsets().round_lengths()
        band = src.read(1, window=window, masked=True)  # no-data pixels (sea) come back masked
        transform = src.window_transform(window)
        nodata = src.nodata

    rows, cols = np.nonzero(~np.ma.getmaskarray(band))  # only real data, never the sea
    values = band.data[rows, cols].astype("float64")
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    print(f"Window: {band.shape[0]}×{band.shape[1]} pixels, "
          f"valid: {len(values):,}  (no-data value in file: {nodata})")
    return np.asarray(xs), np.asarray(ys), values


def pixels_to_cells(lngs, lats, res: int) -> np.ndarray:
    """Map every pixel centre to its H3 cell (as a 64-bit integer, to save memory)."""
    return np.fromiter(
        (h3i.latlng_to_cell(lat, lng, res) for lat, lng in zip(lats, lngs)),  # lat FIRST
        dtype=np.uint64, count=len(lats),
    )


def build_population(grid_path: Path, tif_path: Path, geom, res: int) -> pd.DataFrame:
    grid = pd.read_parquet(grid_path)
    xs, ys, values = read_pixels(tif_path, geom)
    cells = pixels_to_cells(xs, ys, res)
    inside = shapely.contains_xy(geom, xs, ys)  # is each pixel centre inside the region?

    px = pd.DataFrame({"cell": cells, "pop": values, "inside": inside})
    per_cell = px.groupby("cell").agg(
        pop_total=("pop", "sum"),
        n_pixels=("pop", "size"),
    )
    per_cell["pop_in_region"] = px[px["inside"]].groupby("cell")["pop"].sum()
    per_cell.index = [h3i.int_to_str(c) for c in per_cell.index]  # back to "87…fffff" strings

    # Honesty check: people whose cell is NOT in the Stage 1 grid get dropped below — report it
    outside = ~per_cell.index.isin(grid["hex_id"])
    print(f"People in region but in cells outside the grid (dropped): "
          f"{per_cell.loc[outside, 'pop_in_region'].fillna(0).sum():,.0f}")

    # Keep exactly the Stage 1 cells; a cell with no valid pixels (open sea) gets 0 people
    out = grid[["hex_id", "area_km2", "coverage"]].join(per_cell, on="hex_id")
    out[["pop_total", "pop_in_region", "n_pixels"]] = (
        out[["pop_total", "pop_in_region", "n_pixels"]].fillna(0)
    )
    out["n_pixels"] = out["n_pixels"].astype(int)
    out["density_per_km2"] = out["pop_total"] / out["area_km2"]
    return out


def validate(pop: pd.DataFrame, census_total: float, census_year: int, data_year: int) -> None:
    in_region = pop["pop_in_region"].sum()
    growth = 100 * (in_region - census_total) / census_total
    print(f"Cells: {len(pop)}  (cells with no valid pixels: {(pop['n_pixels'] == 0).sum()})")
    print(f"People inside region ({data_year}):  {in_region:,.0f}")
    print(f"People in all cells (incl. across borders): {pop['pop_total'].sum():,.0f}")
    print(f"Census {census_year}:                 {census_total:,.0f}  → {growth:+.1f}%")
    top = pop.nlargest(3, "pop_total")[["hex_id", "pop_total", "density_per_km2"]]
    print("Most populated cells:\n" + top.to_string(index=False))


def save(pop: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pop.to_parquet(out_path, index=False)
    print(f"Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Population per H3 cell from WorldPop.")
    p.add_argument("--geojson", type=Path, default=Path("data/raw/india_adm1.geojson"))
    p.add_argument("--region", default="Kerala")
    p.add_argument("--res", type=int, default=7)
    p.add_argument("--tif", type=Path, default=Path("data/raw/worldpop/ind_ppp_2018.tif"))
    p.add_argument("--year", type=int, default=2018)
    p.add_argument("--census-total", type=float, default=33_406_061)  # Kerala, Census 2011
    p.add_argument("--census-year", type=int, default=2011)
    a = p.parse_args()

    name = a.region.lower().replace(" ", "_")
    grid_path = Path(f"data/processed/{name}_res{a.res}_grid.parquet")
    geom = load_region(a.geojson, a.region)
    pop = build_population(grid_path, a.tif, geom, a.res)
    validate(pop, a.census_total, a.census_year, a.year)
    save(pop, Path(f"data/processed/{name}_res{a.res}_population_{a.year}.parquet"))


if __name__ == "__main__":
    main()
