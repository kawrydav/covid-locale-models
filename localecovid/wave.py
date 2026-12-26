"""Wave clues: where a state is in its current wave. Every value for week t uses only weeks up to t, as known at the deadline."""
from __future__ import annotations

import numpy as np
import pandas as pd


def table(admissions: pd.Series) -> np.ndarray:
    """One row per week, four columns:
      weeks since the rise began (the lowest 3-week average of log admissions in the past 26 weeks),
      admissions since then, in units of the state's average week over the past 2 years (log(1 + x)),
      early speed of the rise (log change over its first 3 weeks, or so far if younger),
      weeks since the previous peak (the highest 3-week average in the 52 weeks before the rise began)."""
    count = admissions.clip(lower=0).to_numpy(float)
    v = np.log1p(count)
    smooth = pd.Series(v).rolling(3, min_periods=1).mean().to_numpy()
    out = np.full((len(v), 4), np.nan)
    for t in range(len(v)):
        start = max(0, t - 25)
        recent = smooth[start:t + 1]
        if not np.isfinite(v[t]) or not np.isfinite(recent).any():
            continue
        low = start + int(np.nanargmin(recent))
        out[t, 0] = t - low
        past = count[max(0, t - 103):t + 1]
        if np.isfinite(past).sum() >= 52 and np.nanmean(past) > 0:
            out[t, 1] = np.log1p(np.nansum(count[low:t + 1]) / np.nanmean(past))
        out[t, 2] = v[min(low + 3, t)] - v[low]
        before = max(0, low - 52)
        if low - before >= 8 and np.isfinite(smooth[before:low]).any():
            out[t, 3] = t - (before + int(np.nanargmax(smooth[before:low])))
    return out


def clues(snap, location: str, weeks) -> np.ndarray:
    key = ("wave", location)
    if key not in snap.cache:
        snap.cache[key] = pd.DataFrame(table(snap.admissions[location]), index=snap.admissions.index)
    return snap.cache[key].reindex(pd.DatetimeIndex(weeks)).to_numpy()
