import importlib

import numpy as np
import pytest
import xarray as xr

import gchi
from gchi._log import logger
from gchi._version import __version__ as SOFTWARE_VERSION


def test_metric_output_includes_standard_metadata(ds_dict):
    result = gchi.AT(ds_dict)
    assert result.attrs["software"] == "gchi"
    assert result.attrs["software_version"] == SOFTWARE_VERSION
    assert result.attrs["metric"] == "AT"
    assert result.attrs["gchi_category"] == "heat"
    assert result.attrs["severity_threshold_source"] == "gchi_default"
    assert result["AT_severity_level"].attrs["units"] == "severity level (0-4)"


def test_custom_thresholds_are_recorded_and_applied(ds_dict):
    result = gchi.AT(ds_dict, severity_thresholds=[100, 110, 120, 130])
    assert result.attrs["severity_threshold_source"] == "user_defined"
    # impossibly high thresholds should keep severity at 0
    assert int(result["AT_severity_level"].max()) == 0


def test_higher_thresholds_do_not_increase_severity(ds_dict):
    default = gchi.TXC(ds_dict)
    strict = gchi.TXC(ds_dict, severity_thresholds=[50, 55, 60, 65])
    assert float(strict["TXC_severity_level"].mean()) <= float(
        default["TXC_severity_level"].mean()
    )


def test_dsd_longer_minimum_spell_reduces_or_equals_counts(ds_dict):
    short = gchi.DSD(ds_dict, min_threshold=1)
    long = gchi.DSD(ds_dict, min_threshold=20)
    assert float(long["DSD"].mean()) <= float(short["DSD"].mean()) + 1e-12


def test_vbrs_is_zero_when_sst_is_too_cold(ds_dict):
    cold = {k: v.copy() for k, v in ds_dict.items()}
    cold["tos"] = xr.full_like(ds_dict["tos"], 5.0).assign_attrs(ds_dict["tos"].attrs)
    cold["tos"].attrs["gchi_prepared"] = True
    result = gchi.VbrS(cold)
    assert float(result["VbrS"].max()) == 0.0
    assert int(result["VbrS_severity_level"].max()) == 0


def test_fwi_without_zone_file_returns_raw_daily_values(ds_dict):
    raw = gchi.FWI(ds_dict, fwi_mask_file=None, environmental_zone_file=None)
    assert "time" in raw.dims
    assert "FWI_severity_level" not in getattr(raw, "data_vars", {})
    assert np.isfinite(raw).any()


def test_wbt_requires_humidity_inputs(ds_dict):
    incomplete = {k: v for k, v in ds_dict.items() if k not in {"hurs", "huss"}}
    with pytest.raises(KeyError):
        gchi.wbt_values(incomplete)


def test_set_verbose_toggles_logger_level():
    gchi.set_verbose(True)
    assert logger.level == 20  # INFO
    gchi.set_verbose(False)
    assert logger.level == 30  # WARNING


def test_calculate_all_summary_runs(ds_dict, environmental_zone_file, capsys):
    results = gchi.calculate_all(
        {"pr": ds_dict["pr"]},
        regrid=False,
        mask_land=False,
        model_grid_file=None,
        land_mask_file=None,
        fwi_mask_file=None,
        VBD_mask_file=None,
        mda8_scale_file=None,
        environmental_zone_file=environmental_zone_file,
    )
    results.summary()
    captured = capsys.readouterr()
    assert "calculated" in captured.out
    assert "skipped" in captured.out


def test_calculate_all_records_metric_failure(ds_dict, environmental_zone_file, monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("forced AT failure")

    calculate_all_mod = importlib.import_module("gchi.calculate_all")
    monkeypatch.setattr(calculate_all_mod, "AT", _boom)
    results = gchi.calculate_all(
        ds_dict,
        environmental_zone_file=environmental_zone_file,
        regrid=False,
        mask_land=False,
        model_grid_file=None,
        land_mask_file=None,
        fwi_mask_file=None,
        VBD_mask_file=None,
        mda8_scale_file=None,
    )
    assert "AT" not in results
    assert "forced AT failure" in results.failed["AT"]
    assert "TXC" in results
