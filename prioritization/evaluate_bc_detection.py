"""Prepare Cycle validation rows with training-fold medians and fixed GFP handling."""
from __future__ import annotations
import numpy as np, pandas as pd
from typing import *
def features(train, valid, extras, gcols, augmented):
    Xt = train[gcols].replace([np.inf, -np.inf], 0).fillna(0).astype(float).reset_index(drop=True)
    Xv = valid[gcols].replace([np.inf, -np.inf], 0).fillna(0).astype(float).reset_index(drop=True)
    if augmented:
        t = train[extras].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        v = valid[extras].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        med = t.median().fillna(0.0)
        Xt = pd.concat([Xt, t.fillna(med).astype(float).reset_index(drop=True)], axis=1)
        Xv = pd.concat([Xv, v.fillna(med).astype(float).reset_index(drop=True)], axis=1)
    return Xt, Xv

from pathlib import Path
import runpy, types
S043=types.SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('gfp_account_projection_baseline.py'))))
