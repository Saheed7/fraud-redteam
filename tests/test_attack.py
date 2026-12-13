import numpy as np
import pandas as pd

from fraud_redteam.attack import evasion_agent, evasion_rate, mutate


class AmountModel:
    """Toy model: risk rises with the amount."""

    def predict_proba(self, X):
        p = np.clip(X["amount"].to_numpy(dtype=float) / 1000, 0, 1)
        return np.column_stack([1 - p, p])


def row(amount=900.0):
    return pd.Series({"amount": amount, "hour": 2, "new_payee": 1, "memo_len": 0})


def test_mutate_only_touches_cheap_features():
    rng = np.random.default_rng(0)
    r = row()
    for _ in range(50):
        m = mutate(r, rng)
        assert set(m.index) == set(r.index)
        assert m["amount"] <= r["amount"]


def test_agent_evades_toy_model_but_respects_amount_floor():
    evaded, q, final = evasion_agent(AmountModel(), row(900), threshold=0.5, budget=100,
                                     rng=np.random.default_rng(0))
    assert evaded and q <= 100
    assert final["amount"] >= 900 * 0.25


def test_agent_fails_when_floor_blocks_evasion():
    evaded, _, _ = evasion_agent(AmountModel(), row(900), threshold=0.1, budget=100,
                                 rng=np.random.default_rng(0))
    assert not evaded   # would need amount < 100, below the 25% floor of 225


def test_evasion_rate_handles_empty_input():
    rate, adv = evasion_rate(AmountModel(), pd.DataFrame(), threshold=0.5)
    assert rate == 0.0 and adv == []
