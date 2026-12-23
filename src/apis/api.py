"""Stage 7 of Apis: answers questions about hexes over HTTP.

    uv run uvicorn apis.api:app --port 8000
    then open http://localhost:8000/docs to try it in the browser

- /layers         where every number comes from
- /hexes          all hexes around a point
- /hexes/{id}     one hex, with a source for every value
- /hospitals      all hospitals around a point

It only reads data/apis.duckdb. A value of null means "unknown", never zero.
"""

from typing import Annotated

import duckdb
import h3
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from apis.store import STORE

RES = 7

app = FastAPI(title="Apis", description="A shared H3 hexagon data layer, with provenance")
# Browsers block a page on one port from reading another unless the server allows it.
# Everything here is public and read-only, so any page may read it.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])

store = duckdb.connect(STORE, read_only=True)

Lat = Annotated[float, Query(ge=-90, le=90)]
Lng = Annotated[float, Query(ge=-180, le=180)]
Rings = Annotated[int, Query(ge=0, le=40, description="how many rings of hexes around the point")]


def rows(sql: str, params: list | None = None) -> list[dict]:
    """Run a query and return each row as {column: value}."""
    result = store.cursor().execute(sql, params or [])  # own cursor: requests run in parallel
    names = [column[0] for column in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def around(table: str, lat: float, lng: float, rings: int) -> dict:
    """Every row of a table within some rings of a point, plus who to credit."""
    center = h3.latlng_to_cell(lat, lng, RES)
    found = rows(f"SELECT * FROM {table} WHERE list_contains(?, hex_id)",
                 [h3.grid_disk(center, rings)])
    credit = rows("SELECT layer_id, attribution, license FROM layers WHERE stored_in = ?", [table])
    return {"center": center, "count": len(found), table: found, "credit": credit}


@app.get("/layers")
def get_layers() -> list[dict]:
    """Every data layer: source, license, date, method and limitations."""
    return rows("SELECT * FROM layers")


@app.get("/hexes")
def get_hexes(lat: Lat, lng: Lng, rings: Rings = 5) -> dict:
    """All hexes around a point."""
    answer = around("cells", lat, lng, rings)
    answer["hexes"] = answer.pop("cells")
    return answer


@app.get("/hexes/{hex_id}")
def get_hex(hex_id: str) -> dict:
    """Everything known about one hex, grouped by where it came from."""
    found = rows("SELECT * FROM cells WHERE hex_id = ?", [hex_id])
    if not found:
        raise HTTPException(404, f"{hex_id} is not in the store")
    layers = [
        {"layer_id": layer["layer_id"], "name": layer["name"], "data_date": layer["data_date"],
         "license": layer["license"], "attribution": layer["attribution"],
         "values": {column: found[0][column] for column in layer["columns"]}}
        for layer in rows("SELECT * FROM layers WHERE stored_in = 'cells'")
    ]
    return {"hex_id": hex_id, "layers": layers}


@app.get("/hospitals")
def get_hospitals(lat: Lat, lng: Lng, rings: Rings = 5) -> dict:
    """All hospitals around a point."""
    return around("hospitals", lat, lng, rings)
