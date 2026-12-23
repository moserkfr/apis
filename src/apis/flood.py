"""Stage 3 of Apis: how much of each hex was flooded, from Sentinel-1 radar.

Smooth water reflects radar away from the satellite, so it looks dark.
We compare the flood day with the same season one year earlier and keep
what turned dark, following the UN-SPIDER recommended practice:

1. smooth both images over 50 m to reduce speckle (grainy radar noise)
2. flood-day value / normal value > 1.25 means "turned dark"
   (both are negative decibels, so a LARGER ratio means DARKER)
3. drop permanent water, steep slopes and tiny isolated patches

Earth Engine does the pixel work and returns three fractions per cell:
- observed_frac: share of the cell the radar saw on both occasions
- land_frac:     share that was seen and is not permanent water
- flooded_frac:  share of that land that was flooded (empty if not seen)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from apis.grid import cell_polygon

ORBIT = 165            # the only orbit with same-season 2017 images AND a 21 Aug 2018 pass
RATIO = 1.25           # UN-SPIDER threshold
SMOOTH_M = 50          # smoothing radius in metres
WATER_MONTHS = 10      # wet at least 10 months a year = permanent water
MAX_SLOPE_DEG = 5      # steeper ground: dark means radar shadow, not flood
SLOPE_M = 90           # measure slope over 90 m: finer elevation data is noisy on flat land
MIN_PATCH_PX = 8       # ignore isolated specks smaller than this
UTM = "EPSG:32643"     # metre-based projection for Kerala
MIN_OBSERVED = 0.5     # a cell counts as "seen" if at least half was observed

# Published flood areas for 21 Aug 2018 (IIRS), in km². Keys: GAUL district names.
PUBLISHED_KM2 = {"Alappuzha": 272, "Kottayam": 136, "Pattanamtitta": 48}


def radar(start: str, end: str) -> ee.ImageCollection:
    return (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", ORBIT))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select("VH")
    )


def elevation(terrain: str) -> ee.Image:
    """Ground height in metres. HydroSHEDS is kept only to compare against."""
    if terrain == "hydrosheds":
        return ee.Image("WWF/HydroSHEDS/03VFDEM")
    return (  # NASADEM has 30 m pixels: average them to SLOPE_M first
        ee.Image("NASA/NASADEM_HGT/001").select("elevation")
        .reduceResolution(ee.Reducer.mean(), maxPixels=64)
        .reproject(crs="EPSG:4326", scale=SLOPE_M)
    )


def flood_image(flood_day: str, base_start: str, base_end: str,
                terrain: str = "nasadem") -> ee.Image:
    """Three 0/1 bands: observed, land, flooded."""
    next_day = str((pd.Timestamp(flood_day) + pd.Timedelta(days=1)).date())
    after = radar(flood_day, next_day).mosaic()
    before = radar(base_start, base_end).median()  # middle value of several dates

    observed = after.mask().And(before.mask())
    ratio = after.focal_mean(SMOOTH_M, "circle", "meters").divide(
        before.focal_mean(SMOOTH_M, "circle", "meters")
    )
    dark = ratio.gt(RATIO).unmask(0, False)

    permanent = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality")
        .unmask(0, False).gte(WATER_MONTHS)
    )
    gentle = ee.Terrain.slope(elevation(terrain)).unmask(0, False).lt(MAX_SLOPE_DEG)

    land = observed.And(permanent.Not())
    candidate = dark.And(land).And(gentle)
    big_enough = candidate.selfMask().connectedPixelCount(MIN_PATCH_PX).gte(MIN_PATCH_PX)
    flooded = candidate.And(big_enough.unmask(0, False))

    return ee.Image.cat(
        observed.rename("observed"), land.rename("land"), flooded.rename("flooded")
    ).unmask(0, False)


def cell_fractions(image: ee.Image, cells: list[str], scale: int) -> list[dict]:
    """Average each 0/1 band over each cell, which gives the fraction of the cell."""
    features = [
        ee.Feature(
            ee.Geometry.Polygon([list(map(list, cell_polygon(c).exterior.coords))], None, False),
            {"hex_id": c},
        )
        for c in cells
    ]
    try:
        result = image.reduceRegions(
            collection=ee.FeatureCollection(features), reducer=ee.Reducer.mean(),
            scale=scale, crs=UTM, tileScale=4,
        ).select([".*"], None, False).getInfo()  # False = don't send the shapes back
        return [f["properties"] for f in result["features"]]
    except ee.EEException as error:
        too_big = any(w in str(error).lower() for w in ("timed out", "memory", "too large"))
        if not too_big or len(cells) <= 5:
            raise
        half = len(cells) // 2  # too much work for one request: split it and try again
        return (cell_fractions(image, cells[:half], scale)
                + cell_fractions(image, cells[half:], scale))


def all_cells(image: ee.Image, cells: list[str], scale: int, batch: int = 100) -> pd.DataFrame:
    batches = [cells[i:i + batch] for i in range(0, len(cells), batch)]
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, part in enumerate(pool.map(lambda b: cell_fractions(image, b, scale), batches), 1):
            rows += part
            print(f"\rCells done: {len(rows):,} of {len(cells):,}  (batch {n}/{len(batches)})",
                  end="", flush=True)
    print()
    return pd.DataFrame(rows)


def to_layer(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn band averages into the columns apps use."""
    raw = raw.fillna(0.0)
    seen = raw["observed"] >= MIN_OBSERVED
    land = raw["land"].to_numpy()
    of_land = np.divide(raw["flooded"].to_numpy(), land, out=np.zeros(len(raw)), where=land > 0)
    return pd.DataFrame({
        "hex_id": raw["hex_id"],
        "observed_frac": raw["observed"],
        "land_frac": raw["land"],
        "flooded_frac": np.where(seen, np.clip(of_land, 0, 1), np.nan),  # unseen = empty, not 0
    })


def report(flood: pd.DataFrame, pop_path: Path) -> None:
    d = flood.merge(pd.read_parquet(pop_path), on="hex_id", validate="one_to_one")
    seen = d["flooded_frac"].notna()
    print(f"Cells seen: {seen.sum():,}   unknown: {(~seen).sum():,} "
          f"(holding {d.loc[~seen, 'pop_in_region'].sum():,.0f} people in the region)")
    for limit in (0.01, 0.05, 0.20):
        print(f"  at least {limit:.0%} flooded: {(d['flooded_frac'] >= limit).sum():,} cells")
    km2 = (d["flooded_frac"] * d["land_frac"] * d["area_km2"] * d["coverage"]).sum()
    exposed = (d["flooded_frac"] * d["pop_in_region"]).sum()
    print(f"Flooded area in region (seen part): {km2:,.0f} km²")
    print(f"Rough people exposed: {exposed:,.0f}  (assumes people are spread evenly in each cell)")
    d["exposed"] = d["flooded_frac"] * d["pop_total"]
    print("Most exposed cells:\n"
          + d.nlargest(5, "exposed")[["hex_id", "flooded_frac", "pop_total", "exposed"]]
          .round(2).to_string(index=False))


def compare_districts(image: ee.Image, scale: int) -> None:
    """Our flooded km² next to published figures for the same day."""
    districts = (
        ee.FeatureCollection("FAO/GAUL/2015/level2")
        .filter(ee.Filter.eq("ADM1_NAME", "Kerala"))
        .filter(ee.Filter.inList("ADM2_NAME", list(PUBLISHED_KM2)))
    )
    area = image.select("flooded").multiply(ee.Image.pixelArea()).divide(1e6)
    result = area.reduceRegions(
        collection=districts, reducer=ee.Reducer.sum(), scale=scale, crs=UTM, tileScale=8,
    ).select(["ADM2_NAME", "sum"], None, False).getInfo()
    print("District check, 21 Aug 2018 (km² flooded):")
    for f in result["features"]:
        name, ours = f["properties"]["ADM2_NAME"], f["properties"]["sum"]
        print(f"  {name:15} Apis {ours:6.0f}   published {PUBLISHED_KM2[name]:4}")


def main() -> None:
    p = argparse.ArgumentParser(description="Flooded fraction per H3 cell from Sentinel-1.")
    p.add_argument("--population", type=Path,
                   default=Path("data/processed/kerala_res7_population_2018.parquet"))
    p.add_argument("--flood-day", default="2018-08-21")
    p.add_argument("--base-start", default="2017-07-15")
    p.add_argument("--base-end", default="2017-09-16")
    p.add_argument("--scale", type=int, default=20, help="pixel size in metres")
    p.add_argument("--compare-terrain", action="store_true",
                   help="district check with both elevation datasets; saves nothing")
    p.add_argument("--limit", type=int, help="only the first N cells, for a quick test")
    a = p.parse_args()

    ee.Initialize()
    if a.compare_terrain:
        for terrain in ("hydrosheds", "nasadem"):
            print(f"\n{terrain}")
            compare_districts(flood_image(a.flood_day, a.base_start, a.base_end, terrain), a.scale)
        return

    image = flood_image(a.flood_day, a.base_start, a.base_end)
    cells = pd.read_parquet(a.population)["hex_id"].tolist()[: a.limit]

    flood = to_layer(all_cells(image, cells, a.scale))
    report(flood, a.population)
    if a.limit:
        print("Test run: nothing saved")
        return

    out = Path(f"data/processed/kerala_res7_flood_{a.flood_day}.parquet")
    flood.to_parquet(out, index=False)
    print(f"Saved {out}")
    compare_districts(image, a.scale)


if __name__ == "__main__":
    main()
