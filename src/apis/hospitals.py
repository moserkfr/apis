"""Stage 4 of Apis: where the hospitals are, from OpenStreetMap.

    python -m apis.hospitals

1. download everything tagged amenity=hospital around Kerala (only once)
2. keep those inside the same boundary the grid uses
3. count a hospital once if it was mapped twice (same name within 300 m)
4. guess what kind of place it is from its name, because the tag is used loosely
5. note which hex each one is in

OpenStreetMap's license (ODbL) has a share-alike rule for its data. So
hospitals stay in a table of their own, never mixed into the hex columns.
"""

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import h3
import pandas as pd
import shapely

from apis.grid import load_region

RES = 7
SAME_PLACE_M = 300
OVERPASS = "https://overpass-api.de/api/interpreter"
# Checked in this order; the first match wins. Nothing matched = "hospital".
# The Malayalam words mean: animal; ayurveda, homeo; health (centre).
KINDS = {
    "animal": r"veterin|animal|\bpets?\b|മൃഗ",
    "ayush": r"ayur|hom(?:o)?eo|\bsid?dha\b|unani|vaidya|naturopath|ആയു|ഹോമിയോ",
    "health_centre": r"health|\bp\.?h\.?c\b|\bc\.?h\.?c\b|sub.?cent|ആരോഗ്യ",
    "clinic": r"clinic|dental|\beye\b|dispensary|\blab|\bscan",
    "not_a_hospital": r"\bground\b|bus stop|pharmacy|medicals\b",
}
RAW = Path("data/raw/osm_hospitals_kerala.json")
OUT = Path("data/processed/kerala_hospitals.parquet")
FLOOD = Path("data/processed/kerala_res7_flood_2018-08-21.parquet")


def download(region, date: str) -> None:
    """One request for the box around Kerala, with OSM as it was at a fixed moment."""
    west, south, east, north = region.bounds
    query = (
        f'[out:json][timeout:180][date:"{date}T00:00:00Z"]'
        f"[bbox:{south:.4f},{west:.4f},{north:.4f},{east:.4f}];"
        "nwr[amenity=hospital];out center tags;"  # nwr = points, outlines and groups
    )
    request = urllib.request.Request(
        OVERPASS, data=urllib.parse.urlencode({"data": query}).encode(),
        headers={"User-Agent": "apis (github.com/moserkfr/apis)"},  # their rules: say who you are
    )
    print("Asking OpenStreetMap (one request, may take a minute)...")
    with urllib.request.urlopen(request, timeout=240) as response:
        body = response.read()
    answer = json.loads(body)
    if answer.get("remark") or not answer["elements"]:  # Overpass reports timeouts here
        raise RuntimeError(f"Incomplete answer: {answer.get('remark', 'no hospitals')}")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_bytes(body)


def read_raw() -> pd.DataFrame:
    rows = []
    for e in json.loads(RAW.read_text(encoding="utf-8"))["elements"]:
        point = e.get("center", e)  # outlines and groups carry a centre, points are the point
        name = e.get("tags", {}).get("name", "").strip()
        rows.append((f"{e['type']}/{e['id']}", name or None, point["lat"], point["lon"]))
    return pd.DataFrame(rows, columns=["osm_id", "name", "lat", "lng"])


def drop_repeats(d: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per place. Unnamed ones are kept: we can't tell if they repeat."""
    d = d.sort_values("osm_id", ascending=False)  # way, relation, node: outlines before points
    drop = []
    for _, group in d.dropna(subset=["name"]).groupby(d["name"].str.casefold()):
        kept = []
        for row in group.itertuples():
            here = (row.lat, row.lng)
            if any(h3.great_circle_distance(here, k, unit="m") <= SAME_PLACE_M for k in kept):
                drop.append(row.Index)
            else:
                kept.append(here)
    return d.drop(drop)


def guess_kind(name) -> str:
    if pd.isna(name):  # pandas stores a missing name as NaN or None
        return "unnamed"
    for kind, words in KINDS.items():
        if re.search(words, name, re.IGNORECASE):
            return kind
    return "hospital"


def report(d: pd.DataFrame) -> None:
    for kind, count in d["kind"].value_counts().items():
        print(f"  {kind:15} {count:5,}")
    d = d[d["kind"] == "hospital"]
    flood = d.merge(pd.read_parquet(FLOOD), on="hex_id", how="left")["flooded_frac"]
    print(f"Counting only kind = hospital: {len(d):,} in {d['hex_id'].nunique():,} hexes")
    for limit in (0.05, 0.20):
        print(f"  in hexes at least {limit:.0%} flooded: {(flood >= limit).sum():,}")
    print(f"  in hexes the radar did not see: {flood.isna().sum():,}")


def main() -> None:
    p = argparse.ArgumentParser(description="Hospitals per hex from OpenStreetMap.")
    p.add_argument("--boundary", type=Path, default=Path("data/raw/india_adm1.geojson"))
    p.add_argument("--region", default="Kerala")
    p.add_argument("--date", default="2026-12-23", help="OSM as it was at the start of this day")
    a = p.parse_args()

    region = load_region(a.boundary, a.region)
    if RAW.exists():
        print(f"Using {RAW} (delete it to download again)")
    else:
        download(region, a.date)

    found = read_raw()
    inside = found[shapely.contains_xy(region, found["lng"], found["lat"])]
    hospitals = drop_repeats(inside).sort_values("osm_id").reset_index(drop=True)
    hospitals["kind"] = [guess_kind(name) for name in hospitals["name"]]
    hospitals["hex_id"] = [
        h3.latlng_to_cell(lat, lng, RES) for lat, lng in zip(hospitals["lat"], hospitals["lng"])
    ]
    print(f"Found: {len(found):,}   in {a.region}: {len(inside):,}   "
          f"after removing repeats: {len(hospitals):,}")
    report(hospitals)
    hospitals.to_parquet(OUT, index=False)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
