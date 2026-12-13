from fraud_redteam.data import ALL_FEATURES, make_transactions


def test_shape_and_fraud_rate():
    X, y = make_transactions(n=20_000, seed=1)
    assert list(X.columns) == ALL_FEATURES
    assert len(X) == len(y) == 20_000
    assert 0.005 < y.mean() < 0.015


def test_app_fraud_hides_in_hard_features():
    X, y = make_transactions(n=50_000, seed=2)
    legit_age = X.loc[y == 0, "device_age_days"].median()
    fraud_age = X.loc[y == 1, "device_age_days"].median()
    # most fraud is APP fraud on the victim's own device, so the median stays high
    assert fraud_age > 0.3 * legit_age
