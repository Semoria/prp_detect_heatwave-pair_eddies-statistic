import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Patch
from pathlib import Path
import warnings
import argparse
import shutil
from netCDF4 import Dataset
import os

import dask
from dask.diagnostics import ProgressBar
from dask.distributed import Client


TIME_CHUNK = 1825
SPACE_CHUNK = 50
WINDOW_CHUNK = 11

# Cartopy/Shapely may emit repetitive geometry warnings during feature clipping.
# These warnings are about drawing internals and do not change computed metrics.
warnings.filterwarnings(
    "ignore",
    message=r"invalid value encountered in (intersects|buffer)",
    category=RuntimeWarning,
)

class MarineHeatwaveForecastEvaluator:
    def __init__(self, climate_mean, climate_90th, lons=None, lats=None):
        self.climate_mean = climate_mean
        self.climate_90th = climate_90th
        self.lons = lons
        self.lats = lats
        
    def calculate_nmhw_index(self, sst):
        temp_anomaly = sst - self.climate_mean
        threshold_range = self.climate_90th - self.climate_mean
        threshold_range = np.where(threshold_range == 0, 1e-10, threshold_range)
        return temp_anomaly / threshold_range
    
    def classify_heatwave_level(self, nmhw_index):
        level_array = np.zeros_like(nmhw_index, dtype=int)
        is_heatwave = nmhw_index > 1
        
        mask_level1 = (nmhw_index > 1) & (nmhw_index <= 2)
        mask_level2 = (nmhw_index > 2) & (nmhw_index <= 3)
        mask_level3 = (nmhw_index > 3) & (nmhw_index <= 4)
        mask_level4 = nmhw_index > 4
        
        level_array[mask_level1] = 1
        level_array[mask_level2] = 2
        level_array[mask_level3] = 3
        level_array[mask_level4] = 4
        
        return level_array, is_heatwave
    
    def calculate_level_score(self, forecast_level, observed_level):
        level_diff = forecast_level - observed_level
        abs_level_diff = np.abs(level_diff)
        
        scores = np.zeros_like(forecast_level, dtype=float)
        mask1 = abs_level_diff <= 2
        mask2 = abs_level_diff >= 3
        
        scores[mask1] = 100 - 20 * abs_level_diff[mask1]
        scores[mask2] = 40
        
        return np.mean(scores)
    
    def evaluate_forecast(self, forecast_sst, observed_sst, 
                         min_score_threshold=85.0, max_temp_error=1.0):
        forecast_nmhw = self.calculate_nmhw_index(forecast_sst)
        observed_nmhw = self.calculate_nmhw_index(observed_sst)
        
        forecast_level, forecast_hw = self.classify_heatwave_level(forecast_nmhw)
        observed_level, observed_hw = self.classify_heatwave_level(observed_nmhw)
        
        temp_error = np.abs(forecast_sst - observed_sst)
        mean_temp_error = np.mean(temp_error)
        temp_error_passed = mean_temp_error < max_temp_error
        
        score = self.calculate_level_score(forecast_level, observed_level)
        score_passed = score > min_score_threshold
        
        forecast_dist = {
            'No MHW': np.sum(forecast_level == 0),
            'Level I': np.sum(forecast_level == 1),
            'Level II': np.sum(forecast_level == 2),
            'Level III': np.sum(forecast_level == 3),
            'Level IV': np.sum(forecast_level == 4)
        }
        observed_dist = {
            'No MHW': np.sum(observed_level == 0),
            'Level I': np.sum(observed_level == 1),
            'Level II': np.sum(observed_level == 2),
            'Level III': np.sum(observed_level == 3),
            'Level IV': np.sum(observed_level == 4)
        }
        
        return {
            'heatwave_occurrence': {
                'forecast_area_ratio': np.mean(forecast_hw) * 100,
                'observed_area_ratio': np.mean(observed_hw) * 100
            },
            'accuracy_assessment': {
                'temperature_error_celsius': mean_temp_error,
                'temperature_error_passed': temp_error_passed,
                'level_score': score,
                'level_score_passed': score_passed,
                'overall_passed': temp_error_passed and score_passed
            },
            'level_distribution': {
                'forecast': forecast_dist,
                'observed': observed_dist
            },
            'data_fields': {
                'forecast_level': forecast_level,
                'observed_level': observed_level,
                'forecast_nmhw': forecast_nmhw,
                'observed_nmhw': observed_nmhw,
                'temperature_error': temp_error
            }
        }
    
    def plot_heatwave_levels(self, result, title_prefix="", save_path=None):
        if self.lons is None or self.lats is None:
            print("Warning: No coordinate information, using matrix indices")
            return self._plot_without_coordinates(result, title_prefix, save_path)
        
        forecast_level = result['data_fields']['forecast_level']
        observed_level = result['data_fields']['observed_level']
        temp_error = result['data_fields']['temperature_error']
        
        level_colors = ['#F0F0F0', '#FFFACD', '#FFD700', '#FF8C00', '#FF4500']
        level_labels = ['No MHW', 'Level I', 'Level II', 'Level III', 'Level IV']
        
        fig = plt.figure(figsize=(18, 10))
        
        if self.lons.ndim == 1:
            lon_grid, lat_grid = np.meshgrid(self.lons, self.lats)
        else:
            lon_grid, lat_grid = self.lons, self.lats
        
        if lon_grid.min() < -150 or lon_grid.max() > 150:
            projection = ccrs.PlateCarree()
        else:
            projection = ccrs.PlateCarree()
        
        ax1 = fig.add_subplot(2, 3, 1, projection=projection)
        self._plot_single_map(ax1, lon_grid, lat_grid, forecast_level, 
                             level_colors, 'Forecast MHW Level')
        ax1.set_title(f'{title_prefix}Forecast MHW Level Distribution', fontsize=16, fontweight='bold')
        
        ax2 = fig.add_subplot(2, 3, 2, projection=projection)
        self._plot_single_map(ax2, lon_grid, lat_grid, observed_level, 
                             level_colors, 'Observed MHW Level')
        ax2.set_title(f'{title_prefix}Observed MHW Level Distribution', fontsize=16, fontweight='bold')
        
        level_diff = forecast_level - observed_level
        ax3 = fig.add_subplot(2, 3, 3, projection=projection)
        diff_colors = ['#0000FF', '#87CEFA', '#F0F0F0', '#FFB6C1', '#FF0000']
        diff_labels = ['Under(>2)', 'Under(1)', 'Match', 'Over(1)', 'Over(>2)']
        
        diff_categories = np.zeros_like(level_diff, dtype=int)
        diff_categories[level_diff <= -2] = 0
        diff_categories[level_diff == -1] = 1
        diff_categories[level_diff == 0] = 2
        diff_categories[level_diff == 1] = 3
        diff_categories[level_diff >= 2] = 4
        
        self._plot_single_map(ax3, lon_grid, lat_grid, diff_categories, 
                             diff_colors, 'Level Difference')
        ax3.set_title('Forecast vs Observed Difference', fontsize=16, fontweight='bold')
        
        ax4 = fig.add_subplot(2, 3, 4, projection=projection)
        error_plot = ax4.pcolormesh(lon_grid, lat_grid, temp_error, 
                                   cmap='RdYlBu_r',
                                   transform=ccrs.PlateCarree(),
                                   vmin=0, vmax=5)
        ax4.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax4.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
        ax4.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
        plt.colorbar(error_plot, ax=ax4, orientation='horizontal', 
                    pad=0.05, label='Temperature Error (°C)')
        ax4.set_title('24h Temperature Error', fontsize=16, fontweight='bold')
        
        ax5 = fig.add_subplot(2, 3, 5, projection=projection)
        forecast_nmhw = result['data_fields']['forecast_nmhw']
        nmhw_plot = ax5.pcolormesh(lon_grid, lat_grid, forecast_nmhw, 
                                  cmap='hot_r',
                                  transform=ccrs.PlateCarree(),
                                  vmin=0, vmax=6)
        ax5.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax5.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
        ax5.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
        plt.colorbar(nmhw_plot, ax=ax5, orientation='horizontal', 
                    pad=0.05, label='NMHW Index')
        ax5.set_title('Forecast NMHW Index', fontsize=16, fontweight='bold')
        
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.axis('off')
        
        accuracy = result['accuracy_assessment']
        hw_ratio = result['heatwave_occurrence']
        
        text_content = [
            'Evaluation Summary',
            '=' * 30,
            f'Temperature Error: {accuracy["temperature_error_celsius"]:.2f}°C',
            f'Temp Test: {"PASS" if accuracy["temperature_error_passed"] else "FAIL"}',
            f'Level Score: {accuracy["level_score"]:.1f}',
            f'Score Test: {"PASS" if accuracy["level_score_passed"] else "FAIL"}',
            '',
            f'Forecast MHW: {hw_ratio["forecast_area_ratio"]:.1f}%',
            f'Observed MHW: {hw_ratio["observed_area_ratio"]:.1f}%',
            '',
            'Overall:',
            f'{"PASS" if accuracy["overall_passed"] else "FAIL"}'
        ]
        
        text_content.extend(['', 'Level Distribution:', '-' * 25])
        dist = result['level_distribution']
        levels = ['No MHW', 'Level I', 'Level II', 'Level III', 'Level IV']
        
        for level in levels:
            text_content.append(
                f'{level:9}: F{dist["forecast"][level]:6} O{dist["observed"][level]:6}'
            )
        
        for i, line in enumerate(text_content):
            if '=' in line or '-' in line:
                ax6.text(0.1, 0.95 - i*0.035, line, fontsize=12, 
                        fontfamily='monospace', weight='bold')
            elif 'Evaluation Summary' in line:
                ax6.text(0.1, 0.95 - i*0.035, line, fontsize=12, 
                        fontweight='bold', color='darkblue')
            elif line in ('PASS', 'FAIL'):
                ax6.text(0.1, 0.95 - i*0.035, line, fontsize=12, 
                        fontweight='bold', 
                        color='green' if line == 'PASS' else 'red')
            else:
                ax6.text(0.1, 0.95 - i*0.035, line, fontsize=12, 
                        fontfamily='monospace')
        
        legend_elements = []
        for i, (color, label) in enumerate(zip(level_colors, level_labels)):
            legend_elements.append(Patch(facecolor=color, edgecolor='black', 
                                        label=label, alpha=0.8))
        
        plt.suptitle(f'MHW Forecast Evaluation - {title_prefix}', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to: {save_path}")
        
        plt.show()
    
    def _plot_single_map(self, ax, lons, lats, data, colors, label):
        cmap = mcolors.ListedColormap(colors)
        
        im = ax.pcolormesh(lons, lats, data, 
                          cmap=cmap,
                          vmin=-0.5, vmax=4.5,
                          transform=ccrs.PlateCarree())
        
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
        ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
        
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', 
                           pad=0.05, fraction=0.046)
        cbar.set_ticks([0, 1, 2, 3, 4])
        cbar.set_ticklabels(['None', 'I', 'II', 'III', 'IV'])
        cbar.set_label(label)
    
    def _plot_without_coordinates(self, result, title_prefix, save_path):
        forecast_level = result['data_fields']['forecast_level']
        observed_level = result['data_fields']['observed_level']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        colors = ['#F0F0F0', '#FFFACD', '#FFD700', '#FF8C00', '#FF4500']
        
        im1 = axes[0].imshow(forecast_level, cmap=mcolors.ListedColormap(colors),
                           vmin=-0.5, vmax=4.5, aspect='auto')
        axes[0].set_title('Forecast MHW Level', fontweight='bold')
        axes[0].set_xlabel('X Index')
        axes[0].set_ylabel('Y Index')
        
        im2 = axes[1].imshow(observed_level, cmap=mcolors.ListedColormap(colors),
                           vmin=-0.5, vmax=4.5, aspect='auto')
        axes[1].set_title('Observed MHW Level', fontweight='bold')
        axes[1].set_xlabel('X Index')
        
        plt.colorbar(im1, ax=axes[0], orientation='horizontal', 
                    pad=0.1, label='MHW Level')
        plt.colorbar(im2, ax=axes[1], orientation='horizontal', 
                    pad=0.1, label='MHW Level')
        
        plt.suptitle(f'{title_prefix}MHW Level Distribution', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

def _sanitize_sst_data(sst_3d):
    sst_3d = np.asarray(sst_3d, dtype=float)
    if sst_3d.ndim != 3:
        raise ValueError(f"Expected 3D SST array [time, lat, lon], got shape={sst_3d.shape}")

    # AISST uses -9999 as missing value; treat unrealistically low values as missing.
    sst_3d = np.where(sst_3d <= -1000, np.nan, sst_3d)
    return sst_3d


def _load_sst_with_xarray(nc_path, sst_var):
    with xr.open_dataset(nc_path) as ds:
        sst_3d = _sanitize_sst_data(ds[sst_var].values)
        lats = ds["latitude"].values
        lons = ds["longitude"].values
    return sst_3d, lats, lons


def _load_sst_with_netcdf4(nc_path, sst_var):
    with Dataset(nc_path, "r") as ds:
        sst_3d = _sanitize_sst_data(ds.variables[sst_var][:])
        lats = np.asarray(ds.variables["latitude"][:])
        lons = np.asarray(ds.variables["longitude"][:])
    return sst_3d, lats, lons


def build_climatology_fields(reference_sst_3d, percentile=90.0):
    """Build 2D climatology fields from a 3D [time, lat, lon] SST cube.

    This function is the core climatology hook. For a full Hobday workflow,
    replace/extend this with daily climatology (day-of-year +/- window)
    computed from a 30-year baseline period.
    """
    reference_sst_3d = np.asarray(reference_sst_3d, dtype=float)
    if reference_sst_3d.ndim != 3:
        raise ValueError(
            f"Expected 3D SST array [time, lat, lon], got shape={reference_sst_3d.shape}"
        )

    finite_vals = reference_sst_3d[np.isfinite(reference_sst_3d)]
    if finite_vals.size == 0:
        raise ValueError("Reference SST data contains no finite values")

    valid_mask = np.isfinite(reference_sst_3d).any(axis=0)

    # Avoid warnings on land or permanently masked points.
    with np.errstate(invalid="ignore"):
        climate_mean = np.nanmean(reference_sst_3d, axis=0)
        climate_90th = np.nanpercentile(reference_sst_3d, percentile, axis=0)

    climate_mean = np.where(valid_mask, climate_mean, np.nan)
    climate_90th = np.where(valid_mask, climate_90th, np.nan)

    fill_value = float(np.mean(finite_vals))
    climate_mean = np.nan_to_num(climate_mean, nan=fill_value)
    climate_90th = np.nan_to_num(climate_90th, nan=climate_mean + 1.0)
    climate_90th = np.maximum(climate_90th, climate_mean + 1e-6)
    return climate_mean, climate_90th


def _ensure_matching_grid(ref_lats, ref_lons, lats, lons):
    if ref_lats.shape != lats.shape or ref_lons.shape != lons.shape:
        raise ValueError(
            "Climatology grid shape does not match input grid shape: "
            f"clim lat/lon={ref_lats.shape}/{ref_lons.shape}, "
            f"input lat/lon={lats.shape}/{lons.shape}"
        )
    if not np.allclose(ref_lats, lats, equal_nan=True) or not np.allclose(ref_lons, lons, equal_nan=True):
        raise ValueError("Climatology lat/lon coordinates do not match input coordinates")


def load_sst_inputs(
    nc_path,
    sst_var="sst",
    forecast_index=0,
    observed_index=1,
    climatology_nc_path=None,
    climatology_sst_var="sst",
):
    nc_path = Path(nc_path)
    if not nc_path.exists():
        raise FileNotFoundError(f"Input file not found: {nc_path}")

    if xr is not None:
        sst_3d, lats, lons = _load_sst_with_xarray(nc_path, sst_var)
    elif Dataset is not None:
        sst_3d, lats, lons = _load_sst_with_netcdf4(nc_path, sst_var)
    else:
        raise ImportError(
            "Need xarray or netCDF4 to read NetCDF files. Install one of them first."
        )

    time_size = sst_3d.shape[0]
    if time_size < 2:
        raise ValueError("SST time dimension must contain at least 2 steps")
    if forecast_index >= time_size or observed_index >= time_size:
        raise IndexError(
            f"forecast_index={forecast_index}, observed_index={observed_index}, time_size={time_size}"
        )

    if climatology_nc_path is None:
        climatology_cube = sst_3d
    else:
        clim_path = Path(climatology_nc_path)
        if not clim_path.exists():
            raise FileNotFoundError(f"Climatology file not found: {clim_path}")

        if xr is not None:
            climatology_cube, clim_lats, clim_lons = _load_sst_with_xarray(clim_path, climatology_sst_var)
        elif Dataset is not None:
            climatology_cube, clim_lats, clim_lons = _load_sst_with_netcdf4(clim_path, climatology_sst_var)
        else:
            raise ImportError(
                "Need xarray or netCDF4 to read NetCDF files. Install one of them first."
            )

        _ensure_matching_grid(clim_lats, clim_lons, lats, lons)

    climate_mean, climate_90th = build_climatology_fields(climatology_cube, percentile=90.0)

    forecast_sst = sst_3d[forecast_index]
    observed_sst = sst_3d[observed_index]

    forecast_sst = np.where(np.isnan(forecast_sst), climate_mean, forecast_sst)
    observed_sst = np.where(np.isnan(observed_sst), climate_mean, observed_sst)

    return {
        "climate_mean": climate_mean,
        "climate_90th": climate_90th,
        "forecast_sst": forecast_sst,
        "observed_sst": observed_sst,
        "lons": lons,
        "lats": lats,
        "time_size": time_size,
    }


def run_sst_evaluation_with_visualization(
    input_file=None,
    output_image=None,
    forecast_index=0,
    observed_index=1,
    climatology_file=None,
):
    project_root = Path(__file__).resolve().parents[0]
    input_file = Path(input_file) if input_file else project_root / "data" / "input" / "AISST_2025110412.nc"
    output_image = Path(output_image) if output_image else project_root / "data" / "output" / "mhw_analysis.png"
    output_image.parent.mkdir(parents=True, exist_ok=True)

    print("Running MHW forecast evaluation using AISST input...\n")
    print(f"Input file: {input_file}")

    data = load_sst_inputs(
        input_file,
        forecast_index=forecast_index,
        observed_index=observed_index,
        climatology_nc_path=climatology_file,
    )

    lons = data["lons"]
    lats = data["lats"]
    print("Data range:")
    print(f"  Lon: {np.min(lons):.2f} to {np.max(lons):.2f}")
    print(f"  Lat: {np.min(lats):.2f} to {np.max(lats):.2f}")
    print(f"  Time steps: {data['time_size']}")
    print(f"  Forecast step: {forecast_index}, Observed step: {observed_index}")

    evaluator = MarineHeatwaveForecastEvaluator(
        data["climate_mean"],
        data["climate_90th"],
        lons,
        lats,
    )

    result = evaluator.evaluate_forecast(data["forecast_sst"], data["observed_sst"])

    print("\nEvaluation:")
    print(f"  Temp Error: {result['accuracy_assessment']['temperature_error_celsius']:.2f}°C")
    print(f"  Level Score: {result['accuracy_assessment']['level_score']:.1f}")
    print(f"  Forecast MHW: {result['heatwave_occurrence']['forecast_area_ratio']:.1f}%")

    print("\nGenerating visualization...")
    evaluator.plot_heatwave_levels(
        result,
        title_prefix=input_file.stem + " ",
        save_path=str(output_image),
    )

    return result


def _resolve_default_glorys_path(project_root):
    candidates = [
        project_root / "data" / "input" / "glorys_sst_all_years.nc",
        project_root / "heatwave" / "glorys_sst_all_years.nc",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _open_threshold_dataset(path, var_name):
    path = Path(path)
    if path.suffix == ".zarr" or path.is_dir():
        ds = xr.open_zarr(path)
    else:
        ds = xr.open_dataset(path)
    if var_name not in ds:
        raise KeyError(f"Variable '{var_name}' not found in threshold file: {path}")
    data = ds[var_name].drop_vars(["quantile"], errors="ignore")
    return ds, data


def _create_optimized_client():
    cpu_total = os.cpu_count() or 16
    n_workers = min(32, cpu_total)
    threads_per_worker = 1
    memory_limit = "5GB"

    print(
        "Starting Dask client: "
        f"n_workers={n_workers}, threads_per_worker={threads_per_worker}, memory_limit={memory_limit}"
    )
    return Client(
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        memory_limit=memory_limit,
    )


def _compute_dayofyear_t90(temp_window, dim_lat, dim_lon):
    try:
        return temp_window.groupby("time.dayofyear").quantile(0.9, dim=["time", "window"])
    except ValueError as exc:
        msg = str(exc)
        if "Aggregation nanquantile" not in msg:
            raise

        print(
            "Quantile with flox failed due to chunking constraints. "
            "Retrying with per-day fallback (xarray quantile, use_flox=False)."
        )
        # Fallback strategy:
        # 1) Slice one day-of-year at a time, so each quantile sees a short time axis.
        # 2) Rechunk that short time axis to a single block (time=-1), satisfying apply_ufunc core-dim rules.
        # This avoids a global time=-1 rechunk over the full multi-decade record.
        day_results = []
        for doy in range(1, 367):
            day_slice = temp_window.where(temp_window["time"].dt.dayofyear == doy, drop=True)
            if day_slice.sizes.get("time", 0) == 0:
                continue

            day_slice = day_slice.chunk(
                {"time": -1, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK, "window": WINDOW_CHUNK}
            )
            with xr.set_options(use_flox=False):
                day_q = day_slice.quantile(0.9, dim=["time", "window"])

            day_q = day_q.expand_dims(dayofyear=[doy])
            day_results.append(day_q)

        if not day_results:
            raise ValueError("Failed to compute T90 fallback: no day-of-year slices available")

        return xr.concat(day_results, dim="dayofyear").sortby("dayofyear")


def _resolve_spatial_dims(da):
    lat_name = "latitude" if "latitude" in da.dims else ("lat" if "lat" in da.dims else None)
    lon_name = "longitude" if "longitude" in da.dims else ("lon" if "lon" in da.dims else None)
    if lat_name is None or lon_name is None:
        raise ValueError(f"Cannot infer lat/lon dims from {da.dims}")
    return lat_name, lon_name


def _resolve_time_dim(da):
    for dim in da.dims:
        if dim.lower() == "time":
            return dim
    return None


def _normalize_dataarray_dims(da):
    rename_map = {}
    time_dim = _resolve_time_dim(da)
    if time_dim is not None and time_dim != "time":
        rename_map[time_dim] = "time"

    if "lat" in da.dims and "latitude" not in da.dims:
        rename_map["lat"] = "latitude"
    if "lon" in da.dims and "longitude" not in da.dims:
        rename_map["lon"] = "longitude"

    if rename_map:
        da = da.rename(rename_map)

    return da


def _pick_var(ds, preferred):
    if preferred in ds.data_vars:
        return preferred
    for name, var in ds.data_vars.items():
        time_ok = any(dim.lower() == "time" for dim in var.dims)
        if time_ok:
            lat_ok = "latitude" in var.dims or "lat" in var.dims
            lon_ok = "longitude" in var.dims or "lon" in var.dims
            if lat_ok and lon_ok:
                return name
    raise KeyError(f"No suitable 3D variable found in dataset. Preferred='{preferred}'")


def _extract_daily_mean(da, target_date):
    start = np.datetime64(target_date)
    end = start + np.timedelta64(1, "D")
    da_day = da.sel(time=slice(start, end - np.timedelta64(1, "ns")))
    if da_day.sizes.get("time", 0) == 0:
        raise ValueError(f"No data available for date {target_date}")
    return da_day.mean(dim="time", skipna=True)


def _build_reference_window_cube(observed_da, forecast_daily_on_obs, target_date, window_days):
    end = np.datetime64(target_date)
    start = end - np.timedelta64(max(1, int(window_days)) - 1, "D")

    obs_window = observed_da.sel(time=slice(start, end))
    if obs_window.sizes.get("time", 0) == 0:
        raise ValueError("Observed dataset has no data in requested window")

    fc_window = forecast_daily_on_obs.sel(time=slice(start, end))
    if fc_window.sizes.get("time", 0) > 0:
        fc_window = fc_window.reindex(time=obs_window.time)
        ref_cube = fc_window.combine_first(obs_window)
    else:
        ref_cube = obs_window

    if ref_cube.sizes.get("time", 0) < 2:
        ref_cube = observed_da
    return ref_cube


def _clip_latlon(da, lat_min, lat_max, lon_min, lon_max):
    lat_dim, lon_dim = _resolve_spatial_dims(da)

    if lat_min > lat_max:
        raise ValueError(f"Invalid latitude bounds: lat_min={lat_min} > lat_max={lat_max}")
    if lon_min > lon_max:
        raise ValueError(f"Invalid longitude bounds: lon_min={lon_min} > lon_max={lon_max}")

    lat_vals = da[lat_dim].values
    lon_vals = da[lon_dim].values

    lat_slice = slice(lat_min, lat_max) if lat_vals[0] <= lat_vals[-1] else slice(lat_max, lat_min)
    lon_slice = slice(lon_min, lon_max) if lon_vals[0] <= lon_vals[-1] else slice(lon_max, lon_min)

    clipped = da.sel({lat_dim: lat_slice, lon_dim: lon_slice})
    if clipped.sizes.get(lat_dim, 0) == 0 or clipped.sizes.get(lon_dim, 0) == 0:
        raise ValueError(
            "No data in requested lat/lon bounds: "
            f"lat=[{lat_min}, {lat_max}], lon=[{lon_min}, {lon_max}]"
        )
    return clipped


def _plot_forecast_day_fields(lons, lats, intensity, index, grade, hw_mask, target_date, save_path):
    if np.ndim(lons) == 1 and np.ndim(lats) == 1:
        lon_grid, lat_grid = np.meshgrid(lons, lats)
    else:
        lon_grid, lat_grid = lons, lats

    fig, axes = plt.subplots(2, 2, figsize=(15, 12), subplot_kw={"projection": ccrs.PlateCarree()})

    im1 = axes[0, 0].pcolormesh(lon_grid, lat_grid, intensity, cmap="Reds", transform=ccrs.PlateCarree())
    axes[0, 0].set_title(f"Forecast Intensity Proxy - {target_date}")
    plt.colorbar(im1, ax=axes[0, 0], orientation="horizontal", pad=0.05)

    im2 = axes[0, 1].pcolormesh(lon_grid, lat_grid, index, cmap="YlOrBr", transform=ccrs.PlateCarree(), vmin=0, vmax=4)
    axes[0, 1].set_title("Forecast Index (N_mhw)")
    plt.colorbar(im2, ax=axes[0, 1], orientation="horizontal", pad=0.05)

    im3 = axes[1, 0].pcolormesh(lon_grid, lat_grid, grade, cmap="YlOrRd", transform=ccrs.PlateCarree(), vmin=0, vmax=4)
    axes[1, 0].set_title("Forecast Grade")
    plt.colorbar(im3, ax=axes[1, 0], orientation="horizontal", pad=0.05)

    im4 = axes[1, 1].pcolormesh(lon_grid, lat_grid, hw_mask.astype(int), cmap="Greens", transform=ccrs.PlateCarree(), vmin=0, vmax=1)
    axes[1, 1].set_title("Forecast Heatwave Mask")
    plt.colorbar(im4, ax=axes[1, 1], orientation="horizontal", pad=0.05)

    for ax in axes.ravel():
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
        ax.gridlines(draw_labels=True, linewidth=0.4, alpha=0.4)

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved forecast day plot: {save_path}")
    plt.show()


def run_forecast_observed_plot_for_date(
    target_date,
    forecast_file,
    forecast_var="thetao",
    observed_file=None,
    observed_var="thetao",
    window_days=30,
    output_analysis_image=None,
    output_forecast_day_image=None,
    interp_method="linear",
    lat_min=18.0,
    lat_max=42.0,
    lon_min=117.0,
    lon_max=140.0,
):
    if target_date is None:
        raise ValueError("When using forecast-vs-observed plot mode, --date is required")

    project_root = Path(__file__).resolve().parents[0]
    observed_file = Path(observed_file) if observed_file else _resolve_default_glorys_path(project_root)
    forecast_file = Path(forecast_file)

    if not forecast_file.exists():
        raise FileNotFoundError(f"Forecast file not found: {forecast_file}")
    if not observed_file.exists():
        raise FileNotFoundError(f"Observed file not found: {observed_file}")

    ds_fc = xr.open_dataset(forecast_file)
    ds_obs = xr.open_dataset(observed_file)
    try:
        fc_var = _pick_var(ds_fc, forecast_var)
        ob_var = _pick_var(ds_obs, observed_var)

        fc = _normalize_dataarray_dims(ds_fc[fc_var].squeeze())
        ob = _normalize_dataarray_dims(ds_obs[ob_var].squeeze())

        fc = _clip_latlon(fc, lat_min, lat_max, lon_min, lon_max)
        ob = _clip_latlon(ob, lat_min, lat_max, lon_min, lon_max)

        fc_lat, fc_lon = _resolve_spatial_dims(fc)
        ob_lat, ob_lon = _resolve_spatial_dims(ob)

        fc_daily = fc.resample(time="1D").mean(skipna=True)
        ob_daily = ob if np.issubdtype(ob.time.dtype, np.datetime64) else ob

        fc_day = _extract_daily_mean(fc_daily, target_date)
        ob_day = _extract_daily_mean(ob_daily, target_date)

        if (fc_lat != ob_lat) or (fc_lon != ob_lon) or (fc_day.sizes.get(fc_lat) != ob_day.sizes.get(ob_lat)) or (fc_day.sizes.get(fc_lon) != ob_day.sizes.get(ob_lon)):
            fc_day_on_obs = fc_day.interp({fc_lat: ob_day[ob_lat], fc_lon: ob_day[ob_lon]}, method=interp_method)
            fc_daily_on_obs = fc_daily.interp({fc_lat: ob_day[ob_lat], fc_lon: ob_day[ob_lon]}, method=interp_method)
        else:
            fc_day_on_obs = fc_day
            fc_daily_on_obs = fc_daily

        fc_day_on_obs = fc_day_on_obs.rename({fc_lat: ob_lat, fc_lon: ob_lon}) if (fc_lat != ob_lat or fc_lon != ob_lon) else fc_day_on_obs
        fc_daily_on_obs = fc_daily_on_obs.rename({fc_lat: ob_lat, fc_lon: ob_lon}) if (fc_lat != ob_lat or fc_lon != ob_lon) else fc_daily_on_obs

        ref_cube = _build_reference_window_cube(ob_daily, fc_daily_on_obs, target_date, window_days)
        climate_mean, climate_90th = build_climatology_fields(ref_cube.values, percentile=90.0)

        evaluator = MarineHeatwaveForecastEvaluator(
            climate_mean,
            climate_90th,
            ob_day[ob_lon].values,
            ob_day[ob_lat].values,
        )

        result = evaluator.evaluate_forecast(fc_day_on_obs.values, ob_day.values)

        intensity_proxy = np.maximum(fc_day_on_obs.values - climate_90th, 0.0)
        forecast_nmhw = result["data_fields"]["forecast_nmhw"]
        forecast_level = result["data_fields"]["forecast_level"]
        hw_mask = forecast_nmhw > 1

        _plot_forecast_day_fields(
            ob_day[ob_lon].values,
            ob_day[ob_lat].values,
            intensity_proxy,
            forecast_nmhw,
            forecast_level,
            hw_mask,
            target_date,
            output_forecast_day_image,
        )

        evaluator.plot_heatwave_levels(
            result,
            title_prefix=f"{target_date} ",
            save_path=str(output_analysis_image) if output_analysis_image else None,
        )
        return result
    finally:
        ds_fc.close()
        ds_obs.close()


def compute_hobday_results_to_zarr(
    sst_file,
    output_zarr,
    sst_var="thetao",
    baseline_start="1993-01-01",
    baseline_end="2022-12-31",
    tc_file=None,
    t90_file=None,
    tc_var="thetao",
    t90_var="thetao",
):
    sst_file = Path(sst_file)
    output_zarr = Path(output_zarr)
    output_zarr.parent.mkdir(parents=True, exist_ok=True)

    auto_tc_zarr = output_zarr.parent / "TC_heatwave.zarr"
    auto_t90_zarr = output_zarr.parent / "T90_heatwave.zarr"

    # Cache-first behavior for default compute workflow.
    # 1) If final result zarr already exists and no explicit thresholds are provided, reuse it.
    # 2) Else if cached threshold zarr exists, reuse thresholds.
    # 3) Else compute thresholds from baseline SST.
    if tc_file is None and t90_file is None and output_zarr.exists():
        print(f"Found existing final result zarr, reusing: {output_zarr}")
        return output_zarr

    if tc_file is None and t90_file is None and auto_tc_zarr.exists() and auto_t90_zarr.exists():
        tc_file = auto_tc_zarr
        t90_file = auto_t90_zarr
        print(f"Found cached threshold zarr: {tc_file} and {t90_file}")

    if not sst_file.exists():
        raise FileNotFoundError(f"SST file not found: {sst_file}")

    client = _create_optimized_client()
    print(f"Dask dashboard: {client.dashboard_link}")
    dask.config.set(
        {
            "array.slicing.split_large_chunks": True,
            "distributed.worker.memory.target": 0.82,
            "distributed.worker.memory.spill": 0.90,
            "distributed.worker.memory.pause": 0.96,
        }
    )

    print(f"Loading SST from: {sst_file}")
    ds0 = xr.open_dataset(sst_file)
    if sst_var not in ds0:
        raise KeyError(f"Variable '{sst_var}' not found in SST file: {sst_file}")

    thetao = ds0[sst_var].squeeze()
    if "time" not in thetao.dims:
        raise ValueError(f"SST variable '{sst_var}' must contain a 'time' dimension")

    dim_lat = "latitude" if "latitude" in thetao.dims else "lat"
    dim_lon = "longitude" if "longitude" in thetao.dims else "lon"
    if dim_lat not in thetao.dims or dim_lon not in thetao.dims:
        raise ValueError(
            f"SST variable dims must include latitude/longitude, got {thetao.dims}"
        )

    thetao = thetao.transpose("time", dim_lat, dim_lon).chunk(
        {"time": TIME_CHUNK, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK}
    )
    land_mask = thetao.isel(time=0).notnull().astype("int8")

    tc_ds_handle = None
    t90_ds_handle = None
    tc_zarr_handle = None
    t90_zarr_handle = None
    computed_thresholds = False
    try:
        if tc_file and t90_file:
            tc_ds_handle, TC = _open_threshold_dataset(tc_file, tc_var)
            t90_ds_handle, T90 = _open_threshold_dataset(t90_file, t90_var)
            TC = TC.squeeze().chunk({"dayofyear": 366, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK})
            T90 = T90.squeeze().chunk({"dayofyear": 366, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK})
            print("Using precomputed TC/T90 threshold files")
        else:
            print("Computing TC/T90 from SST baseline window...")
            computed_thresholds = True
            ds_30y = ds0.sel(time=slice(baseline_start, baseline_end))
            if ds_30y.sizes.get("time", 0) == 0:
                raise ValueError(
                    "Baseline slice is empty. Check baseline_start/baseline_end range."
                )

            baseline_thetao = ds_30y[sst_var].squeeze().transpose("time", dim_lat, dim_lon).chunk(
                {"time": TIME_CHUNK, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK}
            )
            temp_window = baseline_thetao.rolling(time=11, center=True).construct("window")
            TC = temp_window.groupby("time.dayofyear").mean(dim=["time", "window"])
            T90 = _compute_dayofyear_t90(temp_window, dim_lat, dim_lon)
            TC = TC.astype("float32").chunk({"dayofyear": 366, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK})
            T90 = T90.astype("float32").chunk({"dayofyear": 366, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK})

        if computed_thresholds:
            tc_output = output_zarr.parent / "TC_heatwave.zarr"
            t90_output = output_zarr.parent / "T90_heatwave.zarr"

            tc_ds_out = TC.to_dataset(name=tc_var)
            t90_ds_out = T90.to_dataset(name=t90_var)
            for var in tc_ds_out.variables:
                tc_ds_out[var].encoding.clear()
            for var in t90_ds_out.variables:
                t90_ds_out[var].encoding.clear()

            if tc_output.exists():
                shutil.rmtree(tc_output)
            if t90_output.exists():
                shutil.rmtree(t90_output)

            print(f"Writing TC to zarr: {tc_output}")
            with ProgressBar():
                tc_ds_out.to_zarr(tc_output, mode="w", zarr_version=2)

            print(f"Writing T90 to zarr: {t90_output}")
            with ProgressBar():
                t90_ds_out.to_zarr(t90_output, mode="w", zarr_version=2)

            # Re-open thresholds from disk to break dependency graph from baseline computation.
            tc_zarr_handle = xr.open_zarr(tc_output)
            t90_zarr_handle = xr.open_zarr(t90_output)
            TC = tc_zarr_handle[tc_var].squeeze().chunk(
                {"dayofyear": 366, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK}
            )
            T90 = t90_zarr_handle[t90_var].squeeze().drop_vars(["quantile"], errors="ignore").chunk(
                {"dayofyear": 366, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK}
            )

        day_idx = thetao["time"].dt.dayofyear
        tc_aligned = TC.sel(dayofyear=day_idx)
        t90_aligned = T90.sel(dayofyear=day_idx)

        diff_t90 = thetao - t90_aligned
        delta_t = t90_aligned - tc_aligned

        exceed_int = (diff_t90 > 0).astype("int8")
        rolling_sum = exceed_int.rolling(time=5, center=False).sum()
        mhw_tails = rolling_sum == 5
        is_mhw = mhw_tails.rolling(time=5, center=False).max().shift(time=-4).fillna(0).astype("int8")

        intensity = diff_t90.where(is_mhw == 1, 0)
        safe_delta = xr.where(delta_t > 0, delta_t, np.nan)
        index = (intensity / safe_delta).fillna(0)
        grade = np.ceil(index).where(index > 0, 0)

        cumsum = is_mhw.astype("int32").cumsum(dim="time")
        reset = cumsum.where(is_mhw == 0).ffill(dim="time").fillna(0)
        duration = (cumsum - reset).where(is_mhw == 1, 0)

        ds_final = xr.Dataset(
            {
                "intensity": intensity.astype("float32"),
                "index": index.astype("float32"),
                "grade": grade.fillna(0).astype("int8"),
                "duration": duration.astype("int16"),
                "is_mhw": is_mhw.astype("int8"),
                "land_mask": land_mask,
            }
        )

        ds_final = ds_final.drop_vars(["dayofyear"], errors="ignore")
        ds_final = ds_final.chunk({"time": TIME_CHUNK, dim_lat: SPACE_CHUNK, dim_lon: SPACE_CHUNK})
        for var in ds_final.variables:
            ds_final[var].encoding.clear()

        ds_final.attrs.update(
            {
                "method": "Hobday et al. (2016)-style, 11-day rolling climatology and 90th percentile",
                "sst_file": str(sst_file),
                "sst_var": sst_var,
                "baseline_start": baseline_start,
                "baseline_end": baseline_end,
            }
        )

        if output_zarr.exists():
            shutil.rmtree(output_zarr)

        print(f"Writing results to zarr: {output_zarr}")
        with ProgressBar():
            ds_final.to_zarr(output_zarr, mode="w", zarr_version=2)
        print("Done")
        return output_zarr
    finally:
        ds0.close()
        if tc_ds_handle is not None:
            tc_ds_handle.close()
        if t90_ds_handle is not None:
            t90_ds_handle.close()
        if tc_zarr_handle is not None:
            tc_zarr_handle.close()
        if t90_zarr_handle is not None:
            t90_zarr_handle.close()
        client.close()


def plot_mhw_from_zarr(
    zarr_path,
    target_date=None,
    output_image=None,
    lat_min=18.0,
    lat_max=42.0,
    lon_min=117.0,
    lon_max=140.0,
):
    zarr_path = Path(zarr_path)
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr dataset not found: {zarr_path}")

    output_image = Path(output_image) if output_image else None
    if output_image:
        output_image.parent.mkdir(parents=True, exist_ok=True)

    ds = xr.open_zarr(zarr_path)
    try:
        required_vars = ["intensity", "index", "grade", "duration", "land_mask"]
        for var in required_vars:
            if var not in ds:
                raise KeyError(f"Missing required variable '{var}' in zarr dataset")

        if target_date is None:
            target_date = str(ds["time"].values[0])[:10]

        data_day = ds.sel(time=target_date)
        data_day = _clip_latlon(data_day, lat_min, lat_max, lon_min, lon_max)
        ocean_mask = ds["land_mask"] == 1
        ocean_mask = _clip_latlon(ocean_mask, lat_min, lat_max, lon_min, lon_max)
        data_day = data_day.where(ocean_mask)

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        data_day["intensity"].plot(
            ax=axes[0, 0],
            cmap="Reds",
            add_colorbar=True,
            vmin=0,
            cbar_kwargs={"label": "Intensity (degC)"},
        )
        axes[0, 0].set_title(f"Intensity (I_t) - {target_date}")

        data_day["index"].plot(
            ax=axes[0, 1],
            cmap="YlOrBr",
            add_colorbar=True,
            vmin=0,
            vmax=4,
            cbar_kwargs={"label": "Multiple of Delta T"},
        )
        axes[0, 1].set_title("MHW Index (N_mhw)")

        data_day["grade"].plot(
            ax=axes[1, 0],
            cmap="YlOrRd",
            levels=[0, 1, 2, 3, 4, 5],
            add_colorbar=True,
            cbar_kwargs={"label": "Grade (I=1, II=2, III=3, IV=4)"},
        )
        axes[1, 0].set_title("MHW Grade (I-IV)")

        data_day["duration"].plot(
            ax=axes[1, 1],
            cmap="GnBu",
            add_colorbar=True,
            vmin=0,
            cbar_kwargs={"label": "Duration (Days)"},
        )
        axes[1, 1].set_title("Ongoing Duration (Days)")

        plt.tight_layout()
        if output_image:
            plt.savefig(output_image, dpi=300, bbox_inches="tight")
            print(f"Saved plot: {output_image}")
        plt.show()
    finally:
        ds.close()


def build_cli():
    project_root = Path(__file__).resolve().parents[0]
    default_sst_file = _resolve_default_glorys_path(project_root)
    default_plot_zarr = project_root / "data" / "processed" / "mhw" / "mhw_final_results.zarr"
    default_plot_image = project_root / "data" / "output" / "mhw_day_plot.png"

    help_epilog = (
        "\nFull parameter summary:\n"
        "  compute mode:\n"
        "    --sst-file PATH\n"
        "    --sst-var NAME\n"
        "    --output-zarr PATH\n"
        "    --baseline-start YYYY-MM-DD\n"
        "    --baseline-end YYYY-MM-DD\n"
        "    --tc-file PATH\n"
        "    --t90-file PATH\n"
        "    --tc-var NAME\n"
        "    --t90-var NAME\n"
        "  plot mode:\n"
        "    --zarr-path PATH\n"
        "    --date YYYY-MM-DD\n"
        "    --output-image PATH\n"
        "    --forecast-file PATH\n"
        "    --forecast-var NAME\n"
        "    --observed-file PATH\n"
        "    --observed-var NAME\n"
        "    --window-days N\n"
        "    --analysis-image PATH\n"
        "    --forecast-day-image PATH\n"
        "    --interp-method {linear,nearest}\n"
        "    --lat-min FLOAT\n"
        "    --lat-max FLOAT\n"
        "    --lon-min FLOAT\n"
        "    --lon-max FLOAT\n"
        "\nTips:\n"
        "  python heatwave.py compute -h\n"
        "  python heatwave.py plot -h\n"
    )

    parser = argparse.ArgumentParser(
        description="Marine heatwave workflow: compute Hobday-style indices to zarr, or plot from zarr",
        epilog=help_epilog,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--zarr-path",
        default=str(default_plot_zarr),
        help="Top-level shortcut for default plot mode: input zarr path",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Top-level shortcut for default plot mode: target date YYYY-MM-DD",
    )
    parser.add_argument(
        "--output-image",
        default=str(default_plot_image),
        help="Top-level shortcut for default plot mode: output image path",
    )
    parser.add_argument(
        "--forecast-file",
        default=None,
        help="Top-level shortcut for default plot mode: forecast model NetCDF path",
    )
    parser.add_argument(
        "--forecast-var",
        default="thetao",
        help="Top-level shortcut for default plot mode: forecast variable name",
    )
    parser.add_argument(
        "--observed-file",
        default=str(default_sst_file),
        help="Top-level shortcut for default plot mode: observed GLORYS NetCDF path",
    )
    parser.add_argument(
        "--observed-var",
        default="thetao",
        help="Top-level shortcut for default plot mode: observed variable name",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        default=30,
        help="Top-level shortcut for default plot mode: days in climatology fallback window",
    )
    parser.add_argument(
        "--analysis-image",
        default=str(project_root / "data" / "output" / "mhw_analysis.png"),
        help="Top-level shortcut for default plot mode: output path for mhw_analysis figure",
    )
    parser.add_argument(
        "--forecast-day-image",
        default=str(project_root / "data" / "output" / "mhw_day_plot.png"),
        help="Top-level shortcut for default plot mode: output path for forecast day figure",
    )
    parser.add_argument(
        "--interp-method",
        choices=["linear", "nearest"],
        default="linear",
        help="Top-level shortcut for default plot mode: interpolation method for grid alignment",
    )
    parser.add_argument("--lat-min", type=float, default=18.0, help="Top-level plot clip latitude min")
    parser.add_argument("--lat-max", type=float, default=42.0, help="Top-level plot clip latitude max")
    parser.add_argument("--lon-min", type=float, default=117.0, help="Top-level plot clip longitude min")
    parser.add_argument("--lon-max", type=float, default=140.0, help="Top-level plot clip longitude max")

    subparsers = parser.add_subparsers(dest="mode")

    parser_compute = subparsers.add_parser("compute", help="Compute MHW fields and write zarr")
    parser_compute.add_argument(
        "--sst-file",
        default=str(default_sst_file),
        help="Input SST NetCDF path",
    )
    parser_compute.add_argument("--sst-var", default="thetao", help="SST variable name")
    parser_compute.add_argument(
        "--output-zarr",
        default=str(project_root / "data" / "processed" / "mhw" / "mhw_final_results.zarr"),
        help="Output zarr path",
    )
    parser_compute.add_argument(
        "--baseline-start",
        default="1993-01-01",
        help="Baseline start date for TC/T90",
    )
    parser_compute.add_argument(
        "--baseline-end",
        default="2022-12-31",
        help="Baseline end date for TC/T90",
    )
    parser_compute.add_argument("--tc-file", default=None, help="Optional precomputed TC netcdf")
    parser_compute.add_argument("--t90-file", default=None, help="Optional precomputed T90 netcdf")
    parser_compute.add_argument("--tc-var", default="thetao", help="TC variable name")
    parser_compute.add_argument("--t90-var", default="thetao", help="T90 variable name")

    parser_plot = subparsers.add_parser("plot", help="Plot MHW fields from existing zarr")
    parser_plot.add_argument(
        "--zarr-path",
        default=str(project_root / "data" / "processed" / "mhw" / "mhw_final_results.zarr"),
        help="Input zarr path",
    )
    parser_plot.add_argument("--date", default=None, help="Target date, format YYYY-MM-DD")
    parser_plot.add_argument(
        "--output-image",
        default=str(project_root / "data" / "output" / "mhw_day_plot.png"),
        help="Optional output png path",
    )
    parser_plot.add_argument("--forecast-file", default=None, help="Forecast model NetCDF path")
    parser_plot.add_argument("--forecast-var", default="thetao", help="Forecast variable name")
    parser_plot.add_argument(
        "--observed-file",
        default=str(default_sst_file),
        help="Observed GLORYS NetCDF path",
    )
    parser_plot.add_argument("--observed-var", default="thetao", help="Observed variable name")
    parser_plot.add_argument("--window-days", type=int, default=30, help="Days in climatology fallback window")
    parser_plot.add_argument(
        "--analysis-image",
        default=str(project_root / "data" / "output" / "mhw_analysis.png"),
        help="Output path for mhw_analysis comparison figure",
    )
    parser_plot.add_argument(
        "--forecast-day-image",
        default=str(project_root / "data" / "output" / "mhw_day_plot.png"),
        help="Output path for forecast day figure",
    )
    parser_plot.add_argument(
        "--interp-method",
        choices=["linear", "nearest"],
        default="linear",
        help="Interpolation method for grid alignment",
    )
    parser_plot.add_argument("--lat-min", type=float, default=18.0, help="Clip latitude min")
    parser_plot.add_argument("--lat-max", type=float, default=42.0, help="Clip latitude max")
    parser_plot.add_argument("--lon-min", type=float, default=117.0, help="Clip longitude min")
    parser_plot.add_argument("--lon-max", type=float, default=140.0, help="Clip longitude max")

    return parser


def main():
    parser = build_cli()
    args = parser.parse_args()

    if args.mode is None:
        if args.forecast_file:
            run_forecast_observed_plot_for_date(
                target_date=args.date,
                forecast_file=args.forecast_file,
                forecast_var=args.forecast_var,
                observed_file=args.observed_file,
                observed_var=args.observed_var,
                window_days=args.window_days,
                output_analysis_image=args.analysis_image,
                output_forecast_day_image=args.forecast_day_image,
                interp_method=args.interp_method,
                lat_min=args.lat_min,
                lat_max=args.lat_max,
                lon_min=args.lon_min,
                lon_max=args.lon_max,
            )
            return
        plot_mhw_from_zarr(
            zarr_path=args.zarr_path,
            target_date=args.date,
            output_image=args.output_image,
            lat_min=args.lat_min,
            lat_max=args.lat_max,
            lon_min=args.lon_min,
            lon_max=args.lon_max,
        )
        return

    if args.mode == "compute":
        if bool(args.tc_file) != bool(args.t90_file):
            raise ValueError("--tc-file and --t90-file must be provided together")

        compute_hobday_results_to_zarr(
            sst_file=args.sst_file,
            output_zarr=args.output_zarr,
            sst_var=args.sst_var,
            baseline_start=args.baseline_start,
            baseline_end=args.baseline_end,
            tc_file=args.tc_file,
            t90_file=args.t90_file,
            tc_var=args.tc_var,
            t90_var=args.t90_var,
        )
        return

    if args.mode == "plot":
        if args.forecast_file:
            run_forecast_observed_plot_for_date(
                target_date=args.date,
                forecast_file=args.forecast_file,
                forecast_var=args.forecast_var,
                observed_file=args.observed_file,
                observed_var=args.observed_var,
                window_days=args.window_days,
                output_analysis_image=args.analysis_image,
                output_forecast_day_image=args.forecast_day_image,
                interp_method=args.interp_method,
                lat_min=args.lat_min,
                lat_max=args.lat_max,
                lon_min=args.lon_min,
                lon_max=args.lon_max,
            )
            return
        output_image = args.output_image if args.output_image else None
        plot_mhw_from_zarr(
            zarr_path=args.zarr_path,
            target_date=args.date,
            output_image=output_image,
            lat_min=args.lat_min,
            lat_max=args.lat_max,
            lon_min=args.lon_min,
            lon_max=args.lon_max,
        )
        return

    raise ValueError(f"Unknown mode: {args.mode}")

if __name__ == "__main__":
    main()
