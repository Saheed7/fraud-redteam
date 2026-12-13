import pandas as pd

from fraud_redteam.probing import probing_features


def test_probing_features_count_a_stepped_down_attack():
    ts = pd.date_range("2026-12-01 10:00", periods=6, freq="3min")
    attempts = pd.DataFrame({"ts": ts, "customer_id": 1, "payee_id": 9,
                             "amount": [4800, 4100, 3500, 2900, 2400, 1950],
                             "declined": [1, 1, 1, 1, 1, 0]})
    f = probing_features(attempts)
    last = f.iloc[-1]
    assert last["attempts_30m"] == 6
    assert last["declines_30m"] == 5
    assert last["amount_cv_30m"] > 0.25
