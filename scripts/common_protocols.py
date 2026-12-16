"""
Shared, composition-grouped train/test protocol definitions, used by
every Part B analysis script here.

Note on the random_split baseline: an earlier version split by ROW, not
by composition, which let 41 reduced-composition groups straddle both
the train and test side (e.g. several migration paths of the same
material landing on both sides) -- an optimistic, leaky estimate of the
"no distribution shift" baseline. This was caught by a data-leakage
check (script 12) and fixed here with GroupShuffleSplit on
`reduced_formula`, the same composition-grouping unit used everywhere
else in this pipeline. All scripts that use this baseline import
`protocols` from this module rather than defining their own copy.
"""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

SEED = 42


def protocols(df):
    mono = (~df["is_multivalent"]).to_numpy()
    multi = df["is_multivalent"].to_numpy()

    groups = df["reduced_formula"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, groups=groups))
    rand_train = np.zeros(len(df), bool)
    rand_train[tr_idx] = True
    rand_test = np.zeros(len(df), bool)
    rand_test[te_idx] = True

    return {"mono_to_multi": (mono, multi), "multi_to_mono": (multi, mono),
            "random_split": (rand_train, rand_test)}
