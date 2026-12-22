"""Stage 1 of Apis: turn a region's boundary into a grid of H3 cells.

Each cell gets:
- `coverage`: the fraction of the cell inside the region (1.0 inland,
  between 0 and 1 on coasts and borders)
- `area_km2`: the cell's true area

All areas are measured on the WGS84 ellipsoid (via the equal-area
projection EPSG:6933), so every area in Apis uses one Earth model.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import h3
import pandas as pd
from shapely.geometry import Polygon, mapping

WGS84 = "EPSG:4326"  # plain longitude/latitude, what GeoJSON and H3 use
EQUAL_AREA = "EPSG:6933"  # projection on the WGS84 ellipsoid where area is correct, in m²


def load_region(geojson_path: Path, region_name: str):
    """Read the boundary file and return the one region's geometry."""
    gdf = gpd.read_file(geojson_path).to_crs(WGS84)
    match = gdf[gdf["shapeName"] == region_name]
    if len(match) != 1:
        raise ValueError(f"Expected 1 row named {region_name!r}, found {len(match)}")
    geom = match.geometry.iloc[0]
    print(f"Loaded {region_name}: {geom.geom_type}")
    return geom


def cells_for_region(geom, res: int) -> list[str]:
    """All cells at `res` that touch the region (overlap rule)."""
    shape = h3.geo_to_h3shape(mapping(geom))  # reads GeoJSON (lng, lat) order correctly
    return h3.h3shape_to_cells_experimental(shape, res, contain="overlap")


def cell_polygon(cell: str) -> Polygon:
    """The cell's outline as a shapely Polygon."""
    lat_lng = h3.cell_to_boundary(cell)  # H3 returns (lat, lng) pairs...
    return Polygon([(lng, lat) for lat, lng in lat_lng])  # ...shapely needs (lng, lat)


def build_grid(geom, res: int) -> gpd.GeoDataFrame:
    """One row per cell: hex_id, area_km2, coverage (0..1), geometry."""
    cells = cells_for_region(geom, res)
    hexes = gpd.GeoDataFrame(
        {"hex_id": cells}, geometry=[cell_polygon(c) for c in cells], crs=WGS84
    )

    # Measure everything in the equal-area projection (one Earth model)
    hexes_ea = hexes.geometry.to_crs(EQUAL_AREA)
    region_ea = gpd.GeoSeries([geom], crs=WGS84).to_crs(EQUAL_AREA).iloc[0]

    hex_m2 = hexes_ea.area
    hexes["area_km2"] = hex_m2 / 1e6

    # Fully inside → exactly 1.0 (avoids float noise like 0.9999999 on inland cells);
    # only edge cells need the slower intersection
    inside = hexes_ea.within(region_ea)
    edge = ~inside
    hexes["coverage"] = 1.0
    hexes.loc[edge, "coverage"] = (
        hexes_ea[edge].intersection(region_ea).area / hex_m2[edge]
    ).clip(upper=1.0)
    return hexes


def region_area_km2(geom) -> float:
    """The region's own area on the same ellipsoid model."""
    return gpd.GeoSeries([geom], crs=WGS84).to_crs(EQUAL_AREA).area.iloc[0] / 1e6


def validate(grid: gpd.GeoDataFrame, geom, official_km2: float | None) -> None:
    """Check the grid's total area against the region's own area."""
    grid_km2 = (grid["area_km2"] * grid["coverage"]).sum()
    boundary_km2 = region_area_km2(geom)

    print(f"Cells: {len(grid)}  (edge cells with coverage < 1: {(grid['coverage'] < 1).sum()})")
    print(f"Coverage-weighted grid area: {grid_km2:,.0f} km²")
    print(f"Boundary area (ellipsoid):   {boundary_km2:,.0f} km²  "
          f"→ difference {100 * (grid_km2 - boundary_km2) / boundary_km2:+.3f}%")
    if official_km2:
        print(f"Official area:               {official_km2:,.0f} km²")


def save(grid: gpd.GeoDataFrame, out_parquet: Path) -> None:
    """Save the grid table, plus a GeoJSON copy for viewing on geojson.io."""
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid.drop(columns="geometry")).to_parquet(out_parquet, index=False)
    grid.to_file(out_parquet.with_suffix(".geojson"), driver="GeoJSON")
    print(f"Saved {out_parquet} and {out_parquet.with_suffix('.geojson')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an H3 grid for a region.")
    parser.add_argument("--geojson", type=Path, default=Path("data/raw/india_adm1.geojson"))
    parser.add_argument("--region", default="Kerala")
    parser.add_argument("--res", type=int, default=7)
    parser.add_argument("--official-km2", type=float, default=38_863)
    args = parser.parse_args()

    geom = load_region(args.geojson, args.region)
    grid = build_grid(geom, args.res)
    validate(grid, geom, args.official_km2)
    name = args.region.lower().replace(" ", "_")
    save(grid, Path(f"data/processed/{name}_res{args.res}_grid.parquet"))


if __name__ == "__main__":
    main()
