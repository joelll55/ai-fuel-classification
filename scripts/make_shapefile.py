import zipfile
from pathlib import Path
import rasterio
import geopandas as gpd
from shapely.geometry import box

from src.utils import load_config

# Creates a shape file over 

cfg = load_config("configs/pilot.yaml")
s2_path = cfg["paths"]["sentinel2"]

with rasterio.open(s2_path) as src:
    geom = box(*src.bounds)
    crs = src.crs

# Defra Survey Portal expects British National Grid (EPSG:27700)
gdf = gpd.GeoDataFrame({"tile": ["SJ91"]}, geometry=[geom], crs=crs).to_crs("EPSG:27700")

out_path = Path("data/shapefile")
out_path.mkdir(parents=True, exist_ok=True)
shp_path = out_path / "sj91_aoi.shp"
gdf.to_file(shp_path)

# zip the component files for upload to the Defra portal
zip_path = out_path / "sj91_aoi.zip"
with zipfile.ZipFile(zip_path, "w") as zf:
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        f = shp_path.with_suffix(ext)
        if f.exists():
            zf.write(f, arcname=f.name)

print(f"Saved: {zip_path}")