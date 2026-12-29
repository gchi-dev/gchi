import numpy as np
import pytest
import xarray as xr

from constants import (
    HIST_END,
    HIST_START,
    HIST_YEARS,
    LAT,
    LON,
    SKIP_SPATIAL_PREP_KWARGS,
    STUDY_END,
    STUDY_START,
)


def _seasonal_cycle(time, amplitude, phase_doy=80):
    doy = time.day_of_year.values.astype(float)
    return amplitude * np.sin(2 * np.pi * (doy - phase_doy) / 365.25)


def _make_da(time, base, seasonal_amp, noise, units, seed, clip=None, floor=None):
    rng = np.random.RandomState(seed)
    cycle = _seasonal_cycle(time, seasonal_amp)
    data = (
        base
        + cycle[:, None, None]
        + noise * rng.randn(len(time), len(LAT), len(LON))
    )
    if clip is not None:
        data = np.clip(data, clip[0], clip[1])
    if floor is not None:
        data = np.maximum(data, floor)
    da = xr.DataArray(
        data,
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": LAT, "lon": LON},
    )
    da.attrs["units"] = units
    return da


def _make_pr(time, seed):
    """Daily precip with many dry days and occasional heavy events."""
    rng = np.random.RandomState(seed)
    wet = rng.rand(len(time), len(LAT), len(LON)) < 0.35
    amount = rng.gamma(shape=1.2, scale=6.0, size=(len(time), len(LAT), len(LON)))
    data = np.where(wet, amount, 0.0)
    # force a few extreme wet days so percentile metrics have signal
    data[::40] = data[::40] + 25.0
    da = xr.DataArray(
        data,
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": LAT, "lon": LON},
    )
    da.attrs["units"] = "mm day-1"
    return da


def make_climate_dict(start, end, seed=0):
    """Build a complete daily ds_dict covering every gchi metric input."""
    time = xr.date_range(start, end, freq="D")
    tas_c = 18.0 + _seasonal_cycle(time, 16.0)[:, None, None]

    def _temp(offset, noise, var_seed):
        data = tas_c + offset + noise * np.random.RandomState(var_seed).randn(
            len(time), len(LAT), len(LON)
        )
        da = xr.DataArray(
            data + 273.15,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": LAT, "lon": LON},
        )
        da.attrs["units"] = "K"
        return da

    ds = {
        "tas": _temp(0.0, 1.0, seed + 1),
        "tasmax": _temp(5.0, 1.2, seed + 2),
        "tasmin": _temp(-5.0, 1.2, seed + 3),
        "pr": _make_pr(time, seed + 4),
        "hurs": _make_da(time, 65.0, 10.0, 5.0, "%", seed + 5, clip=(5.0, 99.0)),
        "huss": _make_da(time, 0.010, 0.003, 0.001, "1", seed + 6, clip=(0.001, 0.03)),
        "ps": _make_da(time, 101325.0, 200.0, 150.0, "Pa", seed + 7, clip=(90000.0, 105000.0)),
        "sfcWind": _make_da(time, 4.0, 1.0, 1.0, "m s-1", seed + 8, floor=0.1),
        "mrsos": _make_da(time, 25.0, 8.0, 3.0, "kg m-2", seed + 9, floor=1.0),
        "o3": _make_da(time, 4.0e-8, 5.0e-9, 2.0e-9, "mol mol-1", seed + 10, floor=1.0e-9),
        "mmrbc": _make_da(time, 2.0e-9, 5.0e-10, 2.0e-10, "kg kg-1", seed + 11, floor=0.0),
        "mmrdust": _make_da(time, 1.5e-8, 4.0e-9, 1.0e-9, "kg kg-1", seed + 12, floor=0.0),
        "mmroa": _make_da(time, 4.0e-9, 1.0e-9, 3.0e-10, "kg kg-1", seed + 13, floor=0.0),
        "mmrso4": _make_da(time, 3.0e-9, 8.0e-10, 2.0e-10, "kg kg-1", seed + 14, floor=0.0),
        "mmrss": _make_da(time, 5.0e-9, 1.0e-9, 3.0e-10, "kg kg-1", seed + 15, floor=0.0),
        "tos": _make_da(time, 22.0, 4.0, 0.8, "degC", seed + 16),
        "sos": _make_da(time, 26.0, 1.5, 0.5, "psu", seed + 17, clip=(10.0, 37.0)),
    }
    # keep tas consistent with tasmax/tasmin after independent noise
    ds["tas"] = ((ds["tasmax"] + ds["tasmin"]) / 2.0).assign_attrs(units="K")
    return ds


def mark_prepared(ds_dict):
    prepared = {}
    for key, da in ds_dict.items():
        out = da.copy()
        out.attrs = dict(da.attrs)
        out.attrs["gchi_prepared"] = True
        prepared[key] = out
    return prepared


@pytest.fixture(scope="session")
def grid():
    return LAT, LON


@pytest.fixture(scope="session")
def raw_ds_dict():
    return make_climate_dict(STUDY_START, STUDY_END, seed=10)


@pytest.fixture(scope="session")
def ds_dict(raw_ds_dict):
    return mark_prepared(raw_ds_dict)


@pytest.fixture(scope="session")
def hist_dict():
    return make_climate_dict(HIST_START, HIST_END, seed=20)


@pytest.fixture(scope="session")
def base_dict(hist_dict):
    import gchi

    prepped = gchi.prepare_inputs(hist_dict, **SKIP_SPATIAL_PREP_KWARGS)
    pct = gchi.calculate_base_period_percentiles(
        tas=prepped["tas"],
        tasmin=prepped["tasmin"],
        pr=prepped["pr"],
        mrsos=prepped["mrsos"],
        base_years=HIST_YEARS,
    )
    # SPI needs the raw base-period precip as well as percentile fields
    return {**prepped, **pct}


@pytest.fixture(scope="session")
def environmental_zone_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("gchi_ref") / "environmental_zones.nc"
    # integer zone codes 1-18 map to letters A-R; 8 -> H
    zones = xr.DataArray(
        np.full((len(LAT), len(LON)), 8, dtype=float),
        dims=["lat", "lon"],
        coords={"lat": LAT, "lon": LON},
        name="environmental_zone",
    )
    zones.to_dataset().to_netcdf(path)
    return str(path)
