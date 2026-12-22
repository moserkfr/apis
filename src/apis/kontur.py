"""Stage 2b of Apis: cross-check WorldPop against Kontur, an independent population source.

Kontur publishes population on H3 res 8 (~0.7 km²). Seven res-8 cells
roughly make one res-7 cell, so we add Kontur's res-8 people up to
their res-7 parent and compare with WorldPop's pop_total per cell.

Big disagreements don't mean either source is "wrong" — they mark
cells as low confidence, which apps should show rather than hide.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import box

from apis.grid import EQUAL_AREA, WGS84, load_region

BUFFER_DEG = 0.05   # same ~5 km buffer as Stage 2, so edge cells get all their Kontur cells
RATIO_FLAG = 2.0    # flag a cell if one source says ≥2× the other...
MIN_PEOPLE = 500    # ...and the larger value is at least this (ignore tiny, noisy cells)


def load_kontur(gpkg_path: Path, geom) -> gpd.GeoDataFrame:
    """Read only Kontur cells near the region (the file's own CRS is handled for us)."""
    minx, miny, maxx, maxy = geom.bounds
    area = gpd.GeoSeries(
        [box(minx - BUFFER_DEG, miny - BUFFER_DEG, maxx + BUFFER_DEG, maxy + BUFFER_DEG)], crs=WGS84
    )
    kontur = gpd.read_file(gpkg_path, bbox=area).to_crs(WGS84)
    print(f"Kontur cells near region: {len(kontur):,}  (columns: {list(kontur.columns)})")
    return kontur


def to_res7(kontur: gpd.GeoDataFrame, res: int) -> pd.Series:
    """Kontur people summed per res-`res` parent cell."""
    # Don't trust an id column: derive each cell from its centre, then take the parent
    # Centroids are computed in a projected (metre-based) CRS, then brought back to lon/lat
    centres = kontur.to_crs(EQUAL_AREA).geometry.centroid.to_crs(WGS84)
    child_res = 8
    parents = [
        h3.cell_to_parent(h3.latlng_to_cell(pt.y, pt.x, child_res), res)  # lat = y FIRST
        for pt in centres
    ]
    return pd.Series(kontur["population"].to_numpy(), index=parents).groupby(level=0).sum()


def compare(pop: pd.DataFrame, kontur_per_cell: pd.Series) -> pd.DataFrame:
    out = pop.copy()
    out["kontur_pop"] = out["hex_id"].map(kontur_per_cell).fillna(0.0)

    hi = np.maximum(out["pop_total"], out["kontur_pop"])
    lo = np.minimum(out["pop_total"], out["kontur_pop"])
    out["pop_ratio"] = np.where(lo > 0, hi / np.where(lo > 0, lo, 1), np.inf)  # always ≥ 1
    out["low_confidence"] = (out["pop_ratio"] >= RATIO_FLAG) & (hi >= MIN_PEOPLE)
    return out


def report(out: pd.DataFrame, worldpop_year: int, kontur_label: str) -> None:
    wp, kt = out["pop_total"].sum(), out["kontur_pop"].sum()
    corr = np.corrcoef(np.log1p(out["pop_total"]), np.log1p(out["kontur_pop"]))[0, 1]
    flagged = out["low_confidence"]
    print(f"WorldPop {worldpop_year} total in cells: {wp:,.0f}")
    print(f"Kontur {kontur_label} total in cells:  {kt:,.0f}  → {100 * (kt - wp) / wp:+.1f}%")
    print(f"Agreement (correlation of log people per cell): {corr:.3f}")
    print(f"Low-confidence cells (≥{RATIO_FLAG:g}× apart, ≥{MIN_PEOPLE} people): "
          f"{flagged.sum()} of {len(out)}  holding {out.loc[flagged, 'pop_total'].sum():,.0f} WorldPop people")
    worst = out[flagged].nlargest(5, "pop_total")[["hex_id", "pop_total", "kontur_pop", "pop_ratio"]]
    if len(worst):
        print("Biggest flagged cells:\n" + worst.round(1).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-check WorldPop with Kontur per H3 cell.")
    p.add_argument("--geojson", type=Path, default=Path("data/raw/india_adm1.geojson"))
    p.add_argument("--region", default="Kerala")
    p.add_argument("--res", type=int, default=7)
    p.add_argument("--year", type=int, default=2018)
    p.add_argument("--kontur", type=Path, required=True, help="Kontur .gpkg (unzipped)")
    p.add_argument("--kontur-label", default="(file date)")
    a = p.parse_args()

    name = a.region.lower().replace(" ", "_")
    pop_path = Path(f"data/processed/{name}_res{a.res}_population_{a.year}.parquet")
    geom = load_region(a.geojson, a.region)
    out = compare(pd.read_parquet(pop_path), to_res7(load_kontur(a.kontur, geom), a.res))
    report(out, a.year, a.kontur_label)
    out.to_parquet(pop_path, index=False)  # adds kontur_pop, pop_ratio, low_confidence
    print(f"Updated {pop_path}")


if __name__ == "__main__":
    main()
