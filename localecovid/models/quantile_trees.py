"""Quantile trees: LightGBM trees that predict each of the 23 quantiles directly, trained on all states together.
Forecast = latest week + each level's prediction, sorted so levels never cross. Besides the clues, the trees can see where the
state is in its current wave (wave.py) and whether it is holiday time (holiday.py).
Quick mode (quick = true) trains only 7 of the 23 levels and fills in the rest. For trying out ideas, not for submissions."""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from .. import holiday, wave
from ..data import Snapshot
from ..locales import CODES
from ..scoring import LEVELS, QUICK_LEVELS, fill_levels
from .ridge_growth import RidgeGrowth

SETTINGS = dict(objective="quantile", learning_rate=0.06, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.7,
                bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, force_row_wise=True,
                num_threads=1, verbose=-1)
ROUNDS = 120


@dataclass
class QuantileTrees(RidgeGrowth):
    wave: bool = True      # also give the trees the wave clues
    holiday: bool = True   # and the holiday clues
    quick: bool = False    # train 7 levels instead of 23, for tests

    def levels(self) -> np.ndarray:
        return QUICK_LEVELS if self.quick else LEVELS

    def growth(self, models, now: np.ndarray) -> np.ndarray:
        """All 23 quantiles of the growth, in order."""
        q = np.sort([m.predict(now)[0] for m in models])
        return fill_levels(q) if self.quick else q

    def features(self, snap: Snapshot, location: str, weeks, X: np.ndarray) -> np.ndarray:
        """What the trees see: the clues without the column of ones, the wave clues (these may be missing) and the holiday clues."""
        parts = [X[:, 1:]] + ([wave.clues(snap, location, weeks)] if self.wave else []) + ([holiday.clues(weeks)] if self.holiday else [])
        return np.concatenate(parts, axis=1)

    def train(self, snap: Snapshot, step: int):
        """One model per level for `step` weeks ahead, trained on every state's past weeks known at this deadline. Worked out once per deadline."""
        key = ("qtrees", tuple(self.clues), self.summer_weight, self.min_weeks, self.wave, self.holiday, self.quick, step)
        if key not in snap.cache:
            F, y, w = [], [], []
            for name, location in CODES.items():
                if name == "US" or location not in snap.admissions:
                    continue
                c, X, wt = self.inputs(snap, location)
                Xt, yt, ww = self.past_weeks(c, X, wt, step)
                if len(yt) < self.min_weeks:
                    continue
                known = np.isfinite(X[:-step]).all(axis=1) & np.isfinite(c.admissions[step:] - c.admissions[:-step])
                F.append(self.features(snap, location, c.weeks, X)[:-step][known]); y.append(yt); w.append(ww)
            if not F:
                raise ValueError("no state has enough past weeks to train quantile trees")
            F, y, w = np.concatenate(F), np.concatenate(y), np.concatenate(w)
            snap.cache[key] = [lgb.train({**SETTINGS, "alpha": float(a)}, lgb.Dataset(F, y, weight=w), ROUNDS) for a in self.levels()]
        return snap.cache[key]

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if location == "US":
            raise ValueError("US: the quantile trees are for states only")
        c, X, w = self.inputs(snap, location)
        if not np.isfinite(X[-1]).all():
            raise ValueError(f"{location}: missing data in the latest weeks")
        now = self.features(snap, location, c.weeks[-1:], X[-1:])
        return self.to_values(np.array([c.admissions[-1] + self.growth(self.train(snap, h + snap.weeks_to_reference), now)
                                        for h in horizons]))
