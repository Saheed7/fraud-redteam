"""Synthetic payment data with two kinds of fraud.

* APP (authorized push payment) fraud: the victim sends the money from their own
  long-lived device, so device and velocity signals look normal.
* Account takeover (ATO): the attacker uses a fresh device and bursts of activity.
"""
import numpy as np
import pandas as pd

# Features a scammer (or an agent coaching a victim) can shape cheaply
CHEAP = ["amount", "hour", "new_payee", "memo_len"]

# Features that are slow or expensive to fake
HARD = ["device_age_days", "txn_count_24h", "payee_inbound_accts_7d", "on_call_in_session"]

ALL_FEATURES = CHEAP + HARD


def make_transactions(n: int = 200_000, fraud_rate: float = 0.01, app_share: float = 0.6,
                      seed: int = 7) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (features, labels) for n synthetic payments."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < fraud_rate
    app = y & (rng.random(n) < app_share)
    ato = y & ~app
    df = pd.DataFrame({
        "amount": np.where(y, rng.lognormal(5.6, 1.0, n), rng.lognormal(4.2, 1.1, n)),
        "hour": np.where(y & (rng.random(n) < 0.5), rng.choice([0, 1, 2, 3, 22, 23], n),
                         rng.integers(6, 23, n)),
        "new_payee": np.where(y, rng.random(n) < 0.75, rng.random(n) < 0.15).astype(int),
        "memo_len": np.where(y, rng.integers(0, 12, n), rng.integers(0, 40, n)),
        "device_age_days": np.where(ato, rng.exponential(5, n), rng.exponential(400, n)),
        "txn_count_24h": np.where(ato, rng.poisson(5, n), rng.poisson(2, n)),
        "payee_inbound_accts_7d": np.where(y, rng.poisson(4, n), rng.poisson(1, n)),
        # out-of-band signal: customer is on an active phone call during the session
        "on_call_in_session": np.where(app, rng.random(n) < 0.55, rng.random(n) < 0.04).astype(int),
    })
    return df, y.astype(int)
