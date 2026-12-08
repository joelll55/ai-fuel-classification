import argparse
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from src.utils import load_config


def mosaic_at_1m(tif_path: Path, bounds_bng: tuple[float, float, float, float]) -> np.ndarray:
    """Mosaic 1m LiDAR tiles clipped to exact BNG bounds -> 2D float32 array with NaNs."""
    tif_paths = sorted(tif_path.glob("*.tif"))
    if not tif_paths:
        raise FileNotFoundError(f"No .tif files found in {tif_path}")

    srcs = [rasterio.open(p) for p in tif_paths]
    try:
        mosaic, _ = merge(srcs, bounds=bounds_bng, res=1.0, nodata=np.nan)
        arr = mosaic[0].astype(np.float32)
        # convert any leftover raw nodata values (e.g. -9999) to NaN
        for src in srcs:
            if src.nodata is not None and not np.isnan(src.nodata):
                arr[arr == src.nodata] = np.nan
        return arr
    finally:
        for src in srcs:
            src.close()

def aggregate_1m_to_10m(chm_1m: np.ndarray, dtm_1m: np.ndarray) -> np.ndarray:
    """Aggregate 1m arrays into 10x10m blocks -> (4, H/10, W/10) feature stack."""
    h, w = chm_1m.shape
    h10, w10 = h // 10, w // 10

    # Reshape into (H/10, W/10, 100) so each 10m pixel holds its 100 1m samples
    chm_blocks = chm_1m[: h10 * 10, : w10 * 10].reshape(h10, 10, w10, 10).transpose(0, 2, 1, 3).reshape(h10, w10, 100)
    dtm_blocks = dtm_1m[: h10 * 10, : w10 * 10].reshape(h10, 10, w10, 10).transpose(0, 2, 1, 3).reshape(h10, w10, 100)

    with np.errstate(all="ignore"):  # ignore all-NaN slice warnings on nodata blocks
        chm_mean = np.nanmean(chm_blocks, axis=-1)
        chm_p95 = np.nanpercentile(chm_blocks, 95, axis=-1)
        chm_std = np.nanstd(chm_blocks, axis=-1)
        dtm_mean = np.nanmean(dtm_blocks, axis=-1)

    return np.stack([chm_mean, chm_p95, chm_std, dtm_mean], axis=0).astype(np.float32)

def main() -> None:
    parser = argparse.ArgumentParser(description="Build 10m LiDAR CHM/DTM stack aligned to Sentinel-2.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    s2_path = Path(config["paths"]["sentinel2"])
    out_path = Path(config["paths"]["lidar"])
    lidar_dtm_raw = Path(config["paths"]["lidar_raw_dir"]) / "dtm"
    lidar_dsm_raw = Path(config["paths"]["lidar_raw_dir"]) / "dsm"

    # read sentinel-2 grid metadata
    with rasterio.open(s2_path) as s2:
        dst_crs = s2.crs
        dst_transform = s2.transform
        dst_height = s2.height
        dst_width = s2.width
        s2_bounds = s2.bounds

    # convert sentinel-2 vounds to EPSG:27700, padded and snapped to 10m multiples
    minx, miny, maxx, maxy = transform_bounds(dst_crs, "EPSG:27700", *s2_bounds)
    buffer = 50.0  # 50m buffer prevents edge NaNs during reprojection
    bounds_bng = (
        math.floor((minx - buffer) / 10.0) * 10.0,
        math.floor((miny - buffer) / 10.0) * 10.0,
        math.ceil((maxx + buffer) / 10.0) * 10.0,
        math.ceil((maxy + buffer) / 10.0) * 10.0,
    )

    print("Mosaicking 1m DTM and DSM...")
    dtm_1m = mosaic_at_1m(Path(lidar_dtm_raw), bounds_bng)
    dsm_1m = mosaic_at_1m(Path(lidar_dsm_raw), bounds_bng)

    # compute canopy height model at 1m res
    chm_1m = np.maximum(dsm_1m - dtm_1m, 0.0)

    print("Aggregating to 10m features (CHM_mean, CHM_p95, CHM_std, DTM_mean)...")
    lidar_10m_bng = aggregate_1m_to_10m(chm_1m, dtm_1m)
    src_transform = from_origin(bounds_bng[0], bounds_bng[3], 10.0, 10.0)

    # reproject onto the exact sentinel-2 grid
    print("Reprojecting to Sentinel-2 grid...")
    aligned = np.full((4, dst_height, dst_width), np.nan, dtype=np.float32)
    reproject(
        source=lidar_10m_bng,
        destination=aligned,
        src_transform=src_transform,
        src_crs="EPSG:27700",
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )

    # save aligned GeoTIFF
    profile = {
        "driver": "GTiff",
        "height": dst_height,
        "width": dst_width,
        "count": 4,
        "dtype": "float32",
        "crs": dst_crs,
        "transform": dst_transform,
        "nodata": np.nan,
        "compress": "deflate",
    }
    band_names = ["CHM_mean", "CHM_p95", "CHM_std", "DTM_mean"]
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(aligned)
        for i, name in enumerate(band_names, start=1):
            dst.set_band_description(i, name)

    print(f"\nSaved: {out_path} | Shape: {aligned.shape}")
    for i, name in enumerate(band_names):
        b = aligned[i]
        nan_pct = np.isnan(b).mean() * 100
        print(f"  {name:<10} | min: {np.nanmin(b):6.2f} | max: {np.nanmax(b):6.2f} | mean: {np.nanmean(b):6.2f} | NaNs: {nan_pct:.2f}%")

if __name__ == "__main__":
    main()