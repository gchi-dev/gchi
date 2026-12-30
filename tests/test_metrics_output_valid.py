import pytest

import gchi
from constants import SKIP_SPATIAL_CALC_KWARGS


def _assert_valid_severity(ds, metric):
    """
    check that every {metric}_severity_level output stay within the 0-4 scale
    """
    key = f"{metric}_severity_level"
    assert key in ds, f"{metric} result missing {key}"
    sev = ds[key].compute()
    assert sev.notnull().any(), f"{metric} severity is entirely NaN"
    valid = float(sev.min(skipna=True))
    assert valid >= 0, f"{metric} severity level below 0"
    assert float(sev.max(skipna=True)) <= 4, f"{metric} severity level above 4"



_SIMPLE_METRICS = [
    "AT", "HI", "Hu", "WBT", "WBGT", "UTCIhot", "TXC", "TR",
    "UTCIcold", "DSD", "PRXmm", "VbrS", "PM2pt5",
]

_MASKED_METRICS = {
    "FI": {"fire_mask_file": None},
    "HDW": {"fire_mask_file": None},
    "O3": {"mda8_scale_file": None},
    "VSmalaria": {"VBD_mask_file": None},
    "VSzika": {"VBD_mask_file": None},
    "VSdengueAeg": {"VBD_mask_file": None},
    "VSdengueAlb": {"VBD_mask_file": None},
}

_BASE_METRICS = ["HWF", "TNXp", "SPI", "SMSXp", "PR1day", "PR5day"]


@pytest.mark.parametrize("metric", _SIMPLE_METRICS)
def test_simple_metric_runs_and_severity_bounded(ds_dict, metric):
    result = getattr(gchi, metric)(ds_dict)
    _assert_valid_severity(result, metric)


@pytest.mark.parametrize("metric, kwargs", list(_MASKED_METRICS.items()))
def test_masked_metric_runs_and_severity_bounded(ds_dict, metric, kwargs):
    result = getattr(gchi, metric)(ds_dict, **kwargs)
    _assert_valid_severity(result, metric)


@pytest.mark.parametrize("metric", _BASE_METRICS)
def test_base_period_metric_runs_and_severity_bounded(ds_dict, base_dict, metric):
    # HWF detrending needs a reasonably long series; keep the default here
    # and rely on the 2-year synthetic study period being long enough to run
    kwargs = {"detrend": False} if metric == "HWF" else {}
    result = getattr(gchi, metric)(ds_dict, base_dict, **kwargs)
    assert result is not None, f"{metric} returned None"
    _assert_valid_severity(result, metric)


def test_fwi_runs_and_severity_bounded(ds_dict, environmental_zone_file):
    result = gchi.FWI(
        ds_dict,
        fwi_mask_file=None,
        environmental_zone_file=environmental_zone_file,
    )
    _assert_valid_severity(result, "FWI")


def test_calculate_all_runs_every_metric(ds_dict, hist_dict, environmental_zone_file):
    results = gchi.calculate_all(
        ds_dict,
        hist_dict,
        environmental_zone_file=environmental_zone_file,
        **SKIP_SPATIAL_CALC_KWARGS,
    )
    expected = set(_SIMPLE_METRICS) | set(_MASKED_METRICS) | set(_BASE_METRICS) | {"FWI"}
    assert set(results) == expected
    assert results.failed == {}
    for metric in expected:
        _assert_valid_severity(results[metric], metric)
