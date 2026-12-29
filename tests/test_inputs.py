import numpy as np
import pytest
import xarray as xr

import gchi
from constants import HIST_YEARS, SKIP_SPATIAL_PREP_KWARGS
from gchi._core import is_prepared


def test_prepare_inputs_masks_antarctica(raw_ds_dict):
    da = raw_ds_dict["tas"].copy()
    da = da.assign_coords(lat=np.array([-70.0, 10.0]))
    prepped = gchi.prepare_inputs({"tas": da}, **SKIP_SPATIAL_PREP_KWARGS)
    south = prepped["tas"].sel(lat=-70.0)
    north = prepped["tas"].sel(lat=10.0)
    assert bool(south.isnull().all())
    assert bool(north.notnull().any())


def test_prepare_inputs_skips_land_mask_for_ocean_vars(raw_ds_dict, tmp_path):
    mask = xr.DataArray(
        np.array([[True, False], [True, False]]),
        dims=["lat", "lon"],
        coords={"lat": raw_ds_dict["tos"].lat, "lon": raw_ds_dict["tos"].lon},
        name="land_mask",
    )
    mask_path = tmp_path / "land_mask.nc"
    mask.to_dataset().to_netcdf(mask_path)

    prepped = gchi.prepare_inputs(
        {"tas": raw_ds_dict["tas"], "tos": raw_ds_dict["tos"]},
        regrid=False,
        mask_land=True,
        model_grid_file=None,
        land_mask_file=str(mask_path),
    )

    # land mask keeps land cells and clears ocean cells for tas
    assert bool(prepped["tas"].isel(lon=1).isnull().all())
    assert bool(prepped["tas"].isel(lon=0).notnull().any())
    
    # tos is an ocean variable, so the land mask is not applied
    assert bool(prepped["tos"].isel(lon=1).notnull().any())


def test_base_period_percentiles_returns_expected_keys(hist_dict):
    prepped = gchi.prepare_inputs(hist_dict, **SKIP_SPATIAL_PREP_KWARGS)
    base = gchi.calculate_base_period_percentiles(
        tas=prepped["tas"],
        tasmin=prepped["tasmin"],
        pr=prepped["pr"],
        mrsos=prepped["mrsos"],
        base_years=HIST_YEARS,
    )
    for key in [
        "tas",
        "t90p_calday",
        "tasmin_10p",
        "tasmin_5p",
        "tasmin_2p",
        "tasmin_0pt5p",
        "pr",
        "pr_90p",
        "pr_95p",
        "pr_98p",
        "pr_99pt5p",
        "pr5day_90p",
        "mrsos_10p",
        "mrsos_0pt5p",
    ]:
        assert key in base, f"missing base_dict key {key}"
    assert "dayofyear" in base["t90p_calday"].coords
    assert int(base["tas"].time.dt.year.min()) == HIST_YEARS[0]
    assert int(base["tas"].time.dt.year.max()) == HIST_YEARS[1]


def test_base_period_percentiles_raises_when_years_are_missing(hist_dict):
    prepped = gchi.prepare_inputs(hist_dict, **SKIP_SPATIAL_PREP_KWARGS)
    with pytest.raises(ValueError, match="no data found"):
        gchi.calculate_base_period_percentiles(
            tas=prepped["tas"],
            base_years=(1990, 1991),
        )