"""Run the full red-team experiment and log every variant to MLflow.

    python -m fraud_redteam.experiment            # full run (as in the article)
    python -m fraud_redteam.experiment --quick    # small run for CI / smoke tests
"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .attack import evasion_rate
from .data import ALL_FEATURES, make_transactions
from .model import alert_threshold, evaluate, train

BASE_FEATURES = [c for c in ALL_FEATURES if c != "on_call_in_session"]

VARIANTS = {
    "baseline": dict(features=BASE_FEATURES, adversarial=False),
    "baseline_adv": dict(features=BASE_FEATURES, adversarial=True),
    "call_signal": dict(features=ALL_FEATURES, adversarial=False),
    "call_signal_adv": dict(features=ALL_FEATURES, adversarial=True),
}


def run_variant(name, features, adversarial, data, cfg):
    X_tr, X_te, y_tr, y_te = data
    X_tr, X_te = X_tr[features], X_te[features]

    model = train(X_tr, y_tr)
    thr = alert_threshold(model.predict_proba(X_te)[:, 1], cfg.alert_rate)
    n_adv = 0
    if adversarial:
        # attack TRAIN fraud only, never the test set
        p_tr = model.predict_proba(X_tr)[:, 1]
        caught_tr = X_tr[(y_tr == 1) & (p_tr >= thr)]
        _, adv = evasion_rate(model, caught_tr, thr, n=cfg.adv_samples, budget=50, seed=1)
        n_adv = len(adv)
        if n_adv:
            X_tr = pd.concat([X_tr, pd.DataFrame(adv)], ignore_index=True)
            y_tr = np.concatenate([y_tr, np.ones(n_adv, dtype=int)])
            model = train(X_tr, y_tr)

    scores = model.predict_proba(X_te)[:, 1]
    thr = alert_threshold(scores, cfg.alert_rate)
    metrics = evaluate(y_te, scores, thr)
    caught = X_te[(y_te == 1) & (scores >= thr)]
    for b in cfg.budgets:
        metrics[f"evasion_rate_b{b}"], _ = evasion_rate(model, caught, thr, n=cfg.samples, budget=b)
    metrics["n_adversarial_examples"] = n_adv

    with mlflow.start_run(run_name=name):
        mlflow.log_params({"variant": name, "features": ",".join(features),
                           "adversarial_training": adversarial, "n": cfg.n,
                           "alert_rate": cfg.alert_rate, "attack_samples": cfg.samples})
        mlflow.log_metrics(metrics)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200_000, help="number of synthetic payments")
    ap.add_argument("--samples", type=int, default=200, help="caught frauds attacked per evaluation")
    ap.add_argument("--adv-samples", type=int, default=1500, help="train frauds attacked for adversarial training")
    ap.add_argument("--budgets", type=int, nargs="+", default=[10, 50], help="attacker query budgets")
    ap.add_argument("--alert-rate", type=float, default=0.01, help="share of payments sent to review")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--experiment", default="fraud-redteam", help="MLflow experiment name")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--quick", action="store_true", help="small, fast run for CI")
    cfg = ap.parse_args(argv)
    if cfg.quick:
        cfg.n, cfg.samples, cfg.adv_samples = 50_000, 40, 300

    mlflow.set_experiment(cfg.experiment)
    X, y = make_transactions(n=cfg.n)
    data = train_test_split(X, y, test_size=0.3, stratify=y, random_state=7)

    results = {}
    for name in cfg.variants:
        print(f"running {name} ...", flush=True)
        results[name] = run_variant(name, **VARIANTS[name], data=data, cfg=cfg)
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in results[name].items()), flush=True)

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    table = pd.DataFrame(results).T
    table.to_csv(out / "results.csv")
    print("\n" + table.round(3).to_markdown())
    (out / "results.md").write_text(table.round(3).to_markdown() + "\n")
    return results


if __name__ == "__main__":
    main()
