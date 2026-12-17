from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from src.config import DEFAULT_CONFIG_PATH, SplitConfig
from src.features.preprocessor import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor


def _make_synthetic_split_df(
    n_rows: int,
    month: int,
    shift: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    for col in NUMERIC_FEATURES:
        vals = rng.normal(loc=10.0 + shift, scale=2.0, size=n_rows)
        if col == "prev_address_months_count":
            vals[: n_rows // 5] = np.nan
        data[col] = vals

    cat_choices = {
        "payment_type": ["AA", "AB", "AC"],
        "employment_status": ["CA", "CB", "CC"],
        "housing_status": ["BA", "BB", "BC"],
        "source": ["INTERNET", "TELEAPP"],
        "device_os": ["linux", "windows", "other"],
    }
    for col in CATEGORICAL_FEATURES:
        data[col] = rng.choice(cat_choices[col], size=n_rows)

    data["month"] = np.full(n_rows, month, dtype=int)
    data["fraud_bool"] = rng.integers(0, 2, size=n_rows)
    return pd.DataFrame(data)


def test_config_temporal_splits_disjoint_and_chronological() -> None:
    raw_yaml = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    split = SplitConfig(**raw_yaml["split"])

    train_set = set(split.train_months)
    val_set = set(split.val_months)
    test_set = set(split.test_months)
    prod_set = set(split.prod_months)

    # All splits must be non-empty
    assert train_set and val_set and test_set and prod_set

    # Pairwise disjointness (zero overlap across time windows)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert train_set.isdisjoint(prod_set)
    assert val_set.isdisjoint(test_set)
    assert val_set.isdisjoint(prod_set)
    assert test_set.isdisjoint(prod_set)

    # Strictly chronological ordering
    assert max(train_set) < min(val_set)
    assert max(val_set) < min(test_set)
    assert max(test_set) < min(prod_set)


def test_preprocessor_fit_scoped_strictly_to_train_months() -> None:
    train_df = pd.concat(
        [_make_synthetic_split_df(n_rows=80, month=m, shift=0.0, seed=10 + m) for m in range(5)],
        ignore_index=True,
    )
    # Strong distribution shift in test month 6
    test_df = _make_synthetic_split_df(n_rows=200, month=6, shift=100.0, seed=99)
    combined_df = pd.concat([train_df, test_df], ignore_index=True)

    train_only_prep = build_preprocessor()
    train_only_prep.fit(train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    leaky_prep = build_preprocessor()
    leaky_prep.fit(combined_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    train_num_pipe = train_only_prep.named_transformers_["num"]
    leaky_num_pipe = leaky_prep.named_transformers_["num"]

    train_medians = train_num_pipe.named_steps["imputer"].statistics_
    leaky_medians = leaky_num_pipe.named_steps["imputer"].statistics_
    assert not np.allclose(train_medians, leaky_medians), (
        "SimpleImputer medians must differ when test distribution is excluded from fit()"
    )

    train_means = train_num_pipe.named_steps["scaler"].mean_[: len(NUMERIC_FEATURES)]
    leaky_means = leaky_num_pipe.named_steps["scaler"].mean_[: len(NUMERIC_FEATURES)]
    train_vars = train_num_pipe.named_steps["scaler"].var_[: len(NUMERIC_FEATURES)]
    leaky_vars = leaky_num_pipe.named_steps["scaler"].var_[: len(NUMERIC_FEATURES)]

    assert not np.allclose(train_means, leaky_means), (
        "StandardScaler means must reflect train-only statistics"
    )
    assert not np.allclose(train_vars, leaky_vars), (
        "StandardScaler variances must reflect train-only statistics"
    )
