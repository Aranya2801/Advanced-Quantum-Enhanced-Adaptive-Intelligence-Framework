import pandas as pd

from aqiaf.data.generate_synthetic import generate, generate_regime_shift_continuation


def test_continuation_is_contiguous_and_shifted():
    base = generate(n_days=30, seed=1)
    shifted = generate_regime_shift_continuation(base, 30, seed=2, load_multiplier=1.4)
    control = generate_regime_shift_continuation(base, 30, seed=2, load_multiplier=1.0)
    assert shifted["timestamp"].iloc[0] == base["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
    ratio = shifted["load_kw"].median() / control["load_kw"].median()
    assert 1.3 < ratio < 1.5
