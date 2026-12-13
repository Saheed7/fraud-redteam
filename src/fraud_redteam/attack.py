"""A black-box evasion agent: greedy hill-climbing on the model's score.

The agent only changes CHEAP features, and only in ways a real scammer can.
"""
import numpy as np
import pandas as pd

MOVES = ("split", "hour", "payee", "memo")


def mutate(row: pd.Series, rng: np.random.Generator) -> pd.Series:
    r = row.astype(float)          # copy; keeps every feature numeric
    move = rng.choice(MOVES)
    if move == "split":
        r["amount"] *= rng.uniform(0.3, 0.9)      # split the payment
    elif move == "hour":
        r["hour"] = rng.integers(8, 20)           # send in business hours
    elif move == "payee":
        r["new_payee"] = 0                        # "warm up" the payee first
    elif move == "memo":
        r["memo_len"] = rng.integers(10, 40)      # write a normal-looking memo
    return r


def evasion_agent(model, row: pd.Series, threshold: float, budget: int = 50,
                  min_amount_frac: float = 0.25, rng: np.random.Generator | None = None):
    """Try to push one caught fraudulent payment under the alert threshold.

    Returns (evaded, queries_used, final_row).
    """
    rng = rng or np.random.default_rng()
    best, floor = row.copy(), row["amount"] * min_amount_frac
    best_score = model.predict_proba(best.to_frame().T)[0, 1]
    for q in range(1, budget + 1):
        cand = mutate(best, rng)
        if cand["amount"] < floor:                # still has to move real money
            continue
        s = model.predict_proba(cand.to_frame().T)[0, 1]
        if s < best_score:
            best, best_score = cand, s
        if best_score < threshold:
            return True, q, best
    return False, budget, best


def evasion_rate(model, caught_fraud: pd.DataFrame, threshold: float, n: int = 200,
                 budget: int = 50, seed: int = 0):
    """Share of caught fraud the agent turns into missed fraud within `budget` queries.

    Returns (rate, list_of_successful_adversarial_rows).
    """
    if len(caught_fraud) == 0:
        return 0.0, []
    rng = np.random.default_rng(seed)
    sample = caught_fraud.sample(min(n, len(caught_fraud)), random_state=seed)
    results = [evasion_agent(model, r, threshold, budget, rng=rng) for _, r in sample.iterrows()]
    rate = float(np.mean([evaded for evaded, _, _ in results]))
    return rate, [row for evaded, _, row in results if evaded]
