"""Available models. To add one, write a class with `forecast(snapshot, location, horizons)` returning an array of
shape (horizons, 23 quantiles) in weekly admissions, and list it here."""
from .average import Average
from .quantile_trees import QuantileTrees
from .ridge_growth import RidgeGrowth
from .shared_start import SharedStart

MODELS = {"ridge_growth": RidgeGrowth, "shared_start": SharedStart, "average": Average, "quantile_trees": QuantileTrees}
