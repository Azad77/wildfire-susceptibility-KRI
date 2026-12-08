"""
wfs.py - shared configuration and helper functions for the project

  Explainable Machine Learning for Wildfire Susceptibility Mapping in the
  Kurdistan Region of Iraq: Integrating Climate, Topographic and Human
  Drivers with SHAP

All notebooks import this module, so every notebook uses the same study-area
border (KRG shapefile), the same 500 m analysis grid, the same paths and the
same random seed.

Data are read from open sources that need no account:
  * Microsoft Planetary Computer STAC (MODIS MCD64A1 v6.1, MOD13Q1 v6.1,
    Copernicus DEM GLO-30, ESA WorldCover, TerraClimate)
  * NASA FIRMS country archive (VIIRS S-NPP 375 m active fires)
  * JRC GHS-POP R2023A (population, 100 m)
  * Geofabrik OpenStreetMap extract for Iraq (roads, waterways, places)
"""
from __future__ import annotations

import os
import sys
import time
import zipfile
from pathlib import Path


def _fix_dll_path():
    """Put the env's Library\\bin on PATH when the conda env was not activated.

    VS Code / Jupyter can start the kernel without `conda activate`. numpy's MKL BLAS
    (libblas.dll -> mkl_rt.3.dll) then loads its threading DLLs (libiomp5md, tbb12) lazily,
    on the first matrix product, and cannot find them -> Windows fatal exception
    0xc06d007f and a silently killed kernel (e.g. matplotlib's np.dot inside imshow/plot).
    """
    if os.name != "nt":
        return
    lib_bin = Path(sys.prefix) / "Library" / "bin"
    paths = os.environ.get("PATH", "").split(os.pathsep)
    if lib_bin.is_dir() and str(lib_bin).lower() not in (p.lower().rstrip("\\") for p in paths):
        os.environ["PATH"] = str(lib_bin) + os.pathsep + os.environ.get("PATH", "")


_fix_dll_path()

import numpy as np  # noqa: E402


# ----------------------------------------------------------------------------
# 0. PROJ / GDAL data folders
# ----------------------------------------------------------------------------
def _fix_proj_gdal_data():
    """Point PROJ and GDAL at the data files of the *running* environment.

    VS Code can start a Jupyter kernel without activating its conda env, and other
    software (QGIS, PostGIS, another env) can leave PROJ_LIB / PROJ_DATA pointing at a
    different proj.db. Either case gives "proj_create: no database context specified".
    """
    pre = Path(sys.prefix)
    proj_cands = [pre / "Library" / "share" / "proj", pre / "share" / "proj"]
    gdal_cands = [pre / "Library" / "share" / "gdal", pre / "share" / "gdal"]
    try:
        import importlib.util
        spec = importlib.util.find_spec("pyproj")
        if spec and spec.origin:
            proj_cands.append(Path(spec.origin).parent / "proj_dir" / "share" / "proj")
    except Exception:  # noqa: BLE001
        pass
    proj_cands += [Path(os.environ[v]) for v in ("PROJ_DATA", "PROJ_LIB") if os.environ.get(v)]
    proj = next((c for c in proj_cands if (c / "proj.db").exists()), None)
    if proj is not None:
        os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = str(proj)
        try:
            import pyproj.datadir
            pyproj.datadir.set_data_dir(str(proj))
        except Exception:  # noqa: BLE001
            pass
    gdal = next((c for c in gdal_cands if (c / "gdalvrt.xsd").exists() or (c / "header.dxf").exists()), None)
    if gdal is not None:
        os.environ["GDAL_DATA"] = str(gdal)


_fix_proj_gdal_data()


# ----------------------------------------------------------------------------
# 1. Paths
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA = PROJECT_DIR / "data"
BOUNDARY_DIR = DATA / "boundary"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
OUT = PROJECT_DIR / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
RAS = OUT / "rasters"
for _d in (RAW, INTERIM, FIG, TAB, RAS, RAW / "osm", RAW / "firms", RAW / "population"):
    _d.mkdir(parents=True, exist_ok=True)

KRG_BORDER_SHP = BOUNDARY_DIR / "Kurdistan_Border.shp"          # KRG official border (1 polygon)
KRG_GOV_SHP = BOUNDARY_DIR / "Kurdistan_4Provinces.shp"         # Duhok, Erbil, Sulaymaniyah, Halabja

# ----------------------------------------------------------------------------
# 2. Study-design constants
# ----------------------------------------------------------------------------
SEED = 42
CRS = "EPSG:32638"            # WGS 84 / UTM zone 38N (same CRS as the KRG shapefile)
RES = 500                     # analysis grid (m) ~ MODIS MCD64A1 pixel
FINE = 100                    # fine grid (m) used for terrain and distance calculations
X0, Y1 = 264_000, 4_140_000   # upper-left corner, snapped outside the KRG bounding box
X1, Y0 = 622_000, 3_810_000   # lower-right corner
W, H = (X1 - X0) // RES, (Y1 - Y0) // RES          # 716 x 660 cells
WF, HF = (X1 - X0) // FINE, (Y1 - Y0) // FINE      # 3580 x 3300 cells
BBOX_LL = [42.2, 34.3, 46.5, 37.5]                 # lon/lat box used for STAC searches

YEARS = list(range(2001, 2026))      # MCD64A1 inventory 2001-2025
TRAIN_YEARS = list(range(2001, 2021))  # model training period
TEST_YEARS = list(range(2021, 2026))   # independent temporal hold-out 2021-2025
CLIM_YEARS = (2001, 2020)              # climatology period for climate / NDVI predictors
FIRE_SEASON = [6, 7, 8, 9]             # June-September

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


# ----------------------------------------------------------------------------
# 3. Grid helpers
# ----------------------------------------------------------------------------
def transform(res: int = RES):
    from rasterio.transform import from_origin
    return from_origin(X0, Y1, res, res)


def shape(res: int = RES):
    return ((Y1 - Y0) // res, (X1 - X0) // res)


def profile(dtype="float32", nodata=np.nan, res: int = RES, count: int = 1):
    h, w = shape(res)
    return dict(driver="GTiff", height=h, width=w, count=count, dtype=dtype,
                crs=CRS, transform=transform(res), nodata=nodata,
                compress="deflate", tiled=True, blockxsize=256, blockysize=256)


def write_tif(path, arr, dtype="float32", nodata=np.nan, res: int = RES, band_names=None):
    import rasterio
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    prof = profile(dtype=dtype, nodata=nodata, res=res, count=arr.shape[0])
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype))
        if band_names:
            for i, n in enumerate(band_names, 1):
                dst.set_band_description(i, n)
    return path


def read_tif(path, band=1, masked=True):
    """Read one band as float32; nodata -> NaN (set masked=False to keep the raw values)."""
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(band).astype("float32")
        if masked and src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
    return a


def cell_centres(res: int = RES):
    h, w = shape(res)
    xs = X0 + (np.arange(w) + 0.5) * res
    ys = Y1 - (np.arange(h) + 0.5) * res
    return np.meshgrid(xs, ys)


def krg_border():
    import geopandas as gpd
    return gpd.read_file(KRG_BORDER_SHP).to_crs(CRS)


def governorates():
    import geopandas as gpd
    g = gpd.read_file(KRG_GOV_SHP).to_crs(CRS)
    return g[["Name", "geometry"]].reset_index(drop=True)


def rasterize_gdf(gdf, value=1, res: int = RES, all_touched=False, dtype="uint8", fill=0):
    from rasterio.features import rasterize
    if hasattr(value, "__len__") and not isinstance(value, str):
        shapes = list(zip(gdf.geometry, value))
    else:
        shapes = [(g, value) for g in gdf.geometry]
    return rasterize(shapes, out_shape=shape(res), transform=transform(res),
                     fill=fill, all_touched=all_touched, dtype=dtype)


def aggregate(fine, factor=RES // FINE, how="mean"):
    """Block-aggregate a fine-grid array (e.g. 100 m) to the 500 m grid."""
    h, w = fine.shape
    a = fine[: h - h % factor, : w - w % factor].reshape(h // factor, factor, w // factor, factor)
    with np.errstate(invalid="ignore"):
        if how == "mean":
            return np.nanmean(a, axis=(1, 3))
        if how == "max":
            return np.nanmax(a, axis=(1, 3))
        if how == "sum":
            return np.nansum(a, axis=(1, 3))
    raise ValueError(how)


# ----------------------------------------------------------------------------
# 4. Data-access helpers
# ----------------------------------------------------------------------------
def stac():
    import planetary_computer
    import pystac_client
    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def search(collection, datetime=None, bbox=BBOX_LL, query=None):
    """STAC search with a few retries (the public API occasionally times out)."""
    if datetime and "/" in datetime and int(datetime[5:9] if False else datetime.split("/")[1][:4]) - int(datetime[:4]) >= 1:
        a, b = datetime.split("/")
        out = []
        for y in range(int(a[:4]), int(b[:4]) + 1):
            lo = a if y == int(a[:4]) else f"{y}-01-01"
            hi = b if y == int(b[:4]) else f"{y}-12-31"
            out += search(collection, f"{lo}/{hi}", bbox, query)
        return out
    for attempt in range(8):
        try:
            s = stac().search(collections=[collection], bbox=bbox, datetime=datetime, query=query)
            return list(s.items())
        except Exception as e:  # noqa: BLE001
            print(f"  search retry {attempt + 1}: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"STAC search failed for {collection}")


def item_date(it):
    """Start date of a STAC item (MODIS items carry start/end instead of a single datetime)."""
    return it.datetime or it.common_metadata.start_datetime


def resign(href):
    import planetary_computer
    return planetary_computer.sign(href)


def warp_to_grid(href, res=RES, resampling="nearest", dst_dtype="float32",
                 src_nodata=None, band=1, retries=5):
    """Reproject one (cloud-optimised) raster onto the project grid. Returns array with NaN outside source."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    dst = np.full(shape(res), np.nan, dtype=dst_dtype)
    for attempt in range(retries):
        try:
            with rasterio.open(resign(href)) as src:
                nod = src_nodata if src_nodata is not None else src.nodata
                reproject(source=rasterio.band(src, band), destination=dst,
                          src_transform=src.transform, src_crs=src.crs, src_nodata=nod,
                          dst_transform=transform(res), dst_crs=CRS, dst_nodata=np.nan,
                          resampling=getattr(Resampling, resampling))
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"  read retry {attempt + 1} ({e.__class__.__name__}: {str(e)[:80]})")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not read {href[:120]}")


def download(url, dest, chunk=1 << 20, retries=5):
    """Download a file once (skipped when it already exists)."""
    import requests
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for c in r.iter_content(chunk):
                        f.write(c)
                tmp.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            print(f"  download retry {attempt + 1}: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Download failed: {url}")


OSM_URL = "https://download.geofabrik.de/asia/iraq-latest-free.shp.zip"
OSM_LAYERS = ["gis_osm_roads_free_1", "gis_osm_waterways_free_1", "gis_osm_places_free_1"]


def ensure_osm():
    """Make sure the three OSM layers exist in data/raw/osm (download + extract if not)."""
    osm = RAW / "osm"
    if all((osm / f"{l}.shp").exists() for l in OSM_LAYERS):
        return osm
    z = download(OSM_URL, RAW / "iraq-latest-free.shp.zip")
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if any(n.startswith(l) for l in OSM_LAYERS) or n == "README":
                zf.extract(n, osm)
    return osm


# ----------------------------------------------------------------------------
# 5. Plot helpers
# ----------------------------------------------------------------------------
def extent():
    return (X0, X1, Y0, Y1)


_RING_CACHE = {}


def shp_rings(path):
    """Polygon rings of a shapefile as a list of (N, 2) arrays, read with pure Python.

    No GDAL / pyogrio / pyproj is loaded. On Windows pip installs, loading geopandas
    (pyogrio + pyproj DLLs) into a kernel that already loaded rasterio's own GDAL/PROJ
    DLLs can hard-crash the kernel. The two KRG shapefiles are already in UTM 38N
    (EPSG:32638), so no reprojection is needed for drawing.
    """
    import struct
    path = Path(path)
    if path in _RING_CACHE:
        return _RING_CACHE[path]
    prj = path.with_suffix(".prj")
    if prj.exists() and "UTM_Zone_38N" not in prj.read_text(errors="ignore"):
        raise ValueError(f"{path.name} is not in UTM 38N; use krg_border()/governorates() instead")
    data = path.read_bytes()
    pos, rings = 100, []
    while pos + 8 <= len(data):
        n = struct.unpack(">i", data[pos + 4:pos + 8])[0] * 2
        c = data[pos + 8:pos + 8 + n]
        pos += 8 + n
        if len(c) < 44 or struct.unpack("<i", c[:4])[0] not in (5, 15, 25):   # polygon types only
            continue
        nparts, npts = struct.unpack("<2i", c[36:44])
        parts = list(struct.unpack(f"<{nparts}i", c[44:44 + 4 * nparts])) + [npts]
        xy = np.frombuffer(c, "<f8", count=2 * npts, offset=44 + 4 * nparts).reshape(-1, 2)
        rings += [xy[parts[i]:parts[i + 1]] for i in range(nparts)]
    _RING_CACHE[path] = rings
    return rings


def _draw_rings(ax, path, **kw):
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(shp_rings(path), **kw))


def base_map(ax, title=None, gov=True):
    _draw_rings(ax, KRG_BORDER_SHP, colors="black", linewidths=0.8, zorder=3)
    if gov:
        _draw_rings(ax, KRG_GOV_SHP, colors="0.35", linewidths=0.4, zorder=3)
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def savefig(fig, name, dpi=300):
    p = FIG / name
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    print("saved", p.relative_to(PROJECT_DIR))
    return p


def versions():
    import importlib
    mods = ["numpy", "pandas", "geopandas", "rasterio", "xarray", "sklearn", "xgboost", "shap",
            "pystac_client", "planetary_computer", "pysheds", "statsmodels"]
    out = {"python": sys.version.split()[0]}
    for m in mods:
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = "not installed"
    return out


# ----------------------------------------------------------------------------
# 6. Predictors
# ----------------------------------------------------------------------------
PREDICTOR_FILES = ["topo_500m", "climate_500m", "vegetation_landcover_500m", "human_500m"]

CANDIDATES = {   # name: (group, label for figures)
    "elevation": ("Topography", "Elevation (m)"),
    "slope": ("Topography", "Slope (°)"),
    "northness": ("Topography", "Northness"),
    "eastness": ("Topography", "Eastness"),
    "tpi": ("Topography", "TPI (m)"),
    "roughness": ("Topography", "Roughness (m)"),
    "twi": ("Topography", "TWI"),
    "tmax_fs": ("Climate", "Tmax Jun–Sep (°C)"),
    "ppt_annual": ("Climate", "Annual precipitation (mm)"),
    "vpd_fs": ("Climate", "VPD Jun–Sep (kPa)"),
    "pdsi_fs": ("Climate", "PDSI Jun–Sep"),
    "ws_fs": ("Climate", "Wind speed Jun–Sep (m/s)"),
    "cwd_annual": ("Climate", "Climatic water deficit (mm)"),
    "ndvi_spring": ("Vegetation", "Spring NDVI"),
    "frac_tree": ("Vegetation", "Tree cover fraction"),
    "frac_grass": ("Vegetation", "Grassland fraction"),
    "frac_crop": ("Vegetation", "Cropland fraction"),
    "dist_road": ("Human", "Distance to road (km)"),
    "dist_main_road": ("Human", "Distance to main road (km)"),
    "dist_settlement": ("Human", "Distance to settlement (km)"),
    "dist_river": ("Human", "Distance to river (km)"),
    "dist_cropland": ("Human", "Distance to cropland (km)"),
    "dist_border": ("Human", "Distance to int. border (km)"),
    "pop_density": ("Human", "Population density 5 km (log10)"),
}

# A-priori priority used to break ties in the |r| > 0.8 screening: when two predictors are
# highly correlated, the one listed first is kept. The order follows the research hypotheses
# (H1: human access variables, H3: maximum temperature) and favours direct process variables
# over proxies (e.g. Tmax over elevation, slope over roughness).
PRIORITY = ["tmax_fs", "ppt_annual", "slope", "dist_road", "dist_settlement", "dist_cropland",
            "ndvi_spring", "frac_tree", "pop_density", "dist_border", "elevation", "pdsi_fs", "ws_fs",
            "northness", "eastness", "tpi", "twi", "dist_river", "dist_main_road", "frac_grass",
            "frac_crop", "vpd_fs", "cwd_annual", "roughness"]

GROUP_COLORS = {"Climate": "#d95f02", "Topography": "#7570b3", "Vegetation": "#1b9e77", "Human": "#e7298a"}


def load_predictors(names=None):
    """Return {name: 2-D array} for all candidate predictors (500 m grid)."""
    import rasterio
    out = {}
    for f in PREDICTOR_FILES:
        with rasterio.open(INTERIM / f"{f}.tif") as s:
            for i, n in enumerate(s.descriptions, 1):
                if n in CANDIDATES and (names is None or n in names):
                    out[n] = s.read(i).astype("float32")
    return out


def label(n):
    return CANDIDATES.get(n, (None, n))[1]


def group(n):
    return CANDIDATES.get(n, ("Other", n))[0]


def scale_north(ax, length_km=50, loc=(0.04, 0.05), fontsize=8, arrow_xy=(0.06, 0.88)):
    """Add a segmented scale bar (projected metres) and a north arrow to a map axis."""
    from matplotlib.patches import Rectangle
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    bx, by = x0 + loc[0] * (x1 - x0), y0 + loc[1] * (y1 - y0)
    h = 0.012 * (y1 - y0); seg = length_km * 1000 / 2
    for i in range(2):
        ax.add_patch(Rectangle((bx + i * seg, by), seg, h, facecolor="black" if i == 0 else "white",
                               edgecolor="black", lw=0.6, zorder=6))
    for i, lab in enumerate([0, length_km // 2, length_km]):
        ax.text(bx + i * seg, by + 1.8 * h, f"{lab}", ha="center", va="bottom", fontsize=fontsize, zorder=6)
    ax.text(bx + 2 * seg + 0.012 * (x1 - x0), by + 0.5 * h, "km", ha="left", va="center", fontsize=fontsize, zorder=6)
    ax.annotate("", xy=(arrow_xy[0], arrow_xy[1] + 0.07), xytext=arrow_xy, xycoords="axes fraction",
                arrowprops=dict(facecolor="black", edgecolor="black", width=3, headwidth=10, headlength=10), zorder=6)
    ax.text(arrow_xy[0], arrow_xy[1] + 0.085, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=fontsize + 3, weight="bold", zorder=6)
