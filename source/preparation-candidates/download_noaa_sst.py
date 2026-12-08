"""Download NOAA OISST v2.1 data and prepare as 4096x4096 .npy matrix."""
import numpy as np
from scipy.ndimage import zoom
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT = SCRIPT_DIR / "noaa_sst_4096.npy"

print("Opening NOAA OISST data via OPeNDAP...")
import netCDF4 as nc

url = "https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/sst.day.mean.2024.nc"
ds = nc.Dataset(url, "r")

lat = ds.variables["lat"][:].data   # 720:  -89.875 to 89.875
lon = ds.variables["lon"][:].data   # 1440: 0.125 to 359.875
sst_var = ds.variables["sst"]       # (366, 720, 1440) or similar

print(f"  lat: {lat.shape}, lon: {lon.shape}, sst: {sst_var.shape}")

# Take first day (index 0)
sst0 = sst_var[0, :, :].data.astype(np.float32)  # [720, 1440]
ds.close()

# Replace fill values (-999) with NaN, then interpolate
sst0 = np.where(sst0 < -900, np.nan, sst0)

print(f"  SST range: [{np.nanmin(sst0):.1f}, {np.nanmax(sst0):.1f}]")
print(f"  NaN fraction: {np.isnan(sst0).mean():.3f}")

# Fill NaN at land areas with nearest-neighbor interpolation from ocean
# Use a simple approach: fill NaN with the value of the nearest non-NaN in same row
for i in range(sst0.shape[0]):
    row = sst0[i, :]
    nan_mask = np.isnan(row)
    if nan_mask.any() and not nan_mask.all():
        # Forward fill then backward fill
        valid = ~nan_mask
        indices = np.where(valid)[0]
        if len(indices) > 0:
            row[nan_mask] = np.interp(
                np.flatnonzero(nan_mask), np.flatnonzero(valid), row[valid]
            )
    elif nan_mask.all():
        row[:] = 0.0

# Now resize from 720x1440 to 4096x4096 using cubic spline interpolation
print("Resizing to 4096x4096...")
zoom_h = 4096 / sst0.shape[0]
zoom_w = 4096 / sst0.shape[1]
sst_4096 = zoom(sst0, (zoom_h, zoom_w), order=3, mode="reflect")

# Final cleanup: ensure no NaN
sst_4096 = np.nan_to_num(sst_4096, nan=0.0)

# Convert to int16 like ETOPO1 (scale: 0.01 deg C precision)
# SST values are in deg C, typically -2 to 35
# Multiply by 100 to preserve 2 decimal places
sst_int16 = np.clip(sst_4096 * 100, -32768, 32767).astype(np.int16)

np.save(str(OUTPUT), sst_int16)
print(f"Saved: {OUTPUT}")
print(f"  Shape: {sst_int16.shape}, dtype: {sst_int16.dtype}")
print(f"  Range: [{sst_int16.min()}, {sst_int16.max()}] (scaled x100)")
print(f"  Real range: [{sst_int16.min()/100:.1f}, {sst_int16.max()/100:.1f}] deg C")
