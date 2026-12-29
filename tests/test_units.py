import xarray as xr

from gchi._core import check_and_convert_units


def _da(value, units):
    return xr.DataArray([value], dims=["x"], attrs={"units": units})


def test_kelvin_to_celsius():
    out = check_and_convert_units(da=_da(273.15, "K"), input_var="tas", conv_type="C")
    assert abs(float(out[0]) - 0.0) < 1e-6


def test_celsius_to_kelvin():
    out = check_and_convert_units(da=_da(0.0, "degC"), input_var="tas", conv_type="K")
    assert abs(float(out[0]) - 273.15) < 1e-6


def test_percent_to_fraction():
    out = check_and_convert_units(da=_da(50.0, "%"), input_var="hurs", conv_type="fraction")
    assert abs(float(out[0]) - 0.5) < 1e-6


def test_fraction_passthrough():
    out = check_and_convert_units(da=_da(0.5, "fraction"), input_var="hurs", conv_type="fraction")
    assert abs(float(out[0]) - 0.5) < 1e-6


def test_pa_to_hpa():
    out = check_and_convert_units(da=_da(101325.0, "Pa"), input_var="ps", conv_type="hPa")
    assert abs(float(out[0]) - 1013.25) < 1e-6


def test_ms_to_kmh():
    out = check_and_convert_units(da=_da(10.0, "m s-1"), input_var="sfcWind", conv_type="km h-1")
    assert abs(float(out[0]) - 36.0) < 1e-6


def test_kmh_to_ms():
    out = check_and_convert_units(da=_da(36.0, "km h-1"), input_var="sfcWind", conv_type="m s-1")
    assert abs(float(out[0]) - 10.0) < 1e-5


def test_fahrenheit_to_celsius():
    out = check_and_convert_units(da=_da(32.0, "degF"), input_var="tas", conv_type="C")
    assert abs(float(out[0]) - 0.0) < 1e-6


def test_celsius_to_fahrenheit():
    out = check_and_convert_units(da=_da(0.0, "degC"), input_var="tas", conv_type="F")
    assert abs(float(out[0]) - 32.0) < 1e-6


def test_kelvin_to_fahrenheit():
    out = check_and_convert_units(da=_da(273.15, "K"), input_var="tas", conv_type="F")
    assert abs(float(out[0]) - 32.0) < 1e-6


def test_fraction_to_percent():
    out = check_and_convert_units(da=_da(0.25, "fraction"), input_var="hurs", conv_type="%")
    assert abs(float(out[0]) - 25.0) < 1e-6


def test_hpa_to_pa():
    out = check_and_convert_units(da=_da(1013.25, "hPa"), input_var="ps", conv_type="Pa")
    assert abs(float(out[0]) - 101325.0) < 1e-6


def test_precip_flux_to_mm_per_day():
    out = check_and_convert_units(
        da=_da(1.0 / 86400.0, "kg m-2 s-1"), input_var="pr", conv_type="mm day-1"
    )
    assert abs(float(out[0]) - 1.0) < 1e-6


def test_knots_to_ms():
    out = check_and_convert_units(da=_da(1.0, "kts"), input_var="sfcWind", conv_type="m s-1")
    assert abs(float(out[0]) - 0.5144444) < 1e-6


def test_salinity_thousandths_passthrough_to_psu():
    out = check_and_convert_units(da=_da(35.0, "0.001"), input_var="sos", conv_type="psu")
    assert abs(float(out[0]) - 35.0) < 1e-6


def test_guesses_kelvin_when_units_missing():
    da = xr.DataArray([300.0], dims=["x"])
    out = check_and_convert_units(da=da, input_var="tas", conv_type="C")
    assert abs(float(out[0]) - 26.85) < 1e-6
    assert out.attrs["units_guessed"] == "True"

def test_guesses_celsius_when_units_missing():
    da = xr.DataArray([20.0], dims=["x"])
    out = check_and_convert_units(da=da, input_var="tas", conv_type="F")
    assert abs(float(out[0]) - 68.0) < 1e-6
    assert out.attrs["units_guessed"] == "True"


def test_guesses_fahrenheit_when_units_missing():
    da = xr.DataArray([86.0], dims=["x"])
    out = check_and_convert_units(da=da, input_var="tas", conv_type="C")
    assert abs(float(out[0]) - 30.0) < 1e-6
    assert out.attrs["units_guessed"] == "True"


def test_guesses_precip_flux_when_units_missing():
    da = xr.DataArray([1.0 / 86400.0], dims=["x"])
    out = check_and_convert_units(da=da, input_var="pr", conv_type="mm day-1")
    assert abs(float(out[0]) - 1.0) < 1e-6
    assert out.attrs["units_guessed"] == "True"
