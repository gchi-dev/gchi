import numpy as np

# study / base periods used by the synthetic climate fixtures
STUDY_START = "2011-01-01"
STUDY_END = "2012-12-31"
HIST_START = "2006-01-01"
HIST_END = "2010-12-31"
HIST_YEARS = (2006, 2010)

LAT = np.array([10.0, 11.0])
LON = np.array([20.0, 21.0])

SKIP_SPATIAL_PREP_KWARGS = {
    "regrid": False,
    "mask_land": False,
    "model_grid_file": None,
    "land_mask_file": None,
}
SKIP_SPATIAL_CALC_KWARGS = {
    **SKIP_SPATIAL_PREP_KWARGS,
    "fwi_mask_file": None,
    "VBD_mask_file": None,
    "mda8_scale_file": None,
}
