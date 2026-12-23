"""Tests for vector_to_raster input handling. WhiteboxTools is not run."""

import os

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString, MultiPolygon, box

whitebox = pytest.importorskip("whitebox")

from leafmap import common

POLYGONS = [box(0, 0, 1, 1), box(2, 0, 3, 1), box(4, 0, 5, 1)]
LINES = [LineString([(0, 0), (1, 1)]), LineString([(2, 0), (3, 1)])]


def _frame(geometry, crs="EPSG:4326"):
    fid = list(range(1, len(geometry) + 1))
    return gpd.GeoDataFrame({"FID": fid}, geometry=geometry, crs=crs)


@pytest.fixture
def calls(monkeypatch):
    """Record the WhiteboxTools calls as (tool name, input) pairs."""
    calls = []

    class Recorder:
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args[0]))

    monkeypatch.setattr(whitebox, "WhiteboxTools", Recorder)
    monkeypatch.setattr(common, "image_set_crs", lambda *args: None)
    return calls


@pytest.mark.parametrize(
    "gdf, tool",
    [
        (_frame(POLYGONS).iloc[1:], "vector_polygons_to_raster"),
        (_frame([MultiPolygon(POLYGONS)]), "vector_polygons_to_raster"),
        (_frame([MultiLineString(LINES)]), "vector_lines_to_raster"),
        (_frame(POLYGONS, crs="EPSG:3857"), "vector_polygons_to_raster"),
    ],
    ids=["filtered", "multipolygon", "multilinestring", "projected"],
)
def test_geodataframe_input(calls, tmp_path, gdf, tool):
    common.vector_to_raster(gdf, str(tmp_path / "out.tif"), cell_size=100)

    [(name, path)] = calls
    assert name == tool
    assert str(path).endswith(".shp") and os.path.exists(path)
    assert list(gpd.read_file(path)["FID"]) == list(gdf["FID"])
