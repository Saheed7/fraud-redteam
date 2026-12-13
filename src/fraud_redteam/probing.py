"""Session features that expose an agent probing for a passing payment."""
import pandas as pd


def probing_features(attempts: pd.DataFrame, window: str = "30min") -> pd.DataFrame:
    """One row per payment ATTEMPT (approved, declined or abandoned) with columns
    ts, customer_id, payee_id, amount, declined (0/1)."""
    a = attempts.sort_values("ts").set_index("ts")
    g = a.groupby(["customer_id", "payee_id"])
    roll = g[["amount", "declined"]].rolling(window)
    return pd.DataFrame({
        "attempts_30m": roll["amount"].count(),
        "declines_30m": roll["declined"].sum(),
        # an agent searching for a passing amount produces many near-variants
        "amount_cv_30m": roll["amount"].std() / roll["amount"].mean(),
    }).reset_index()
