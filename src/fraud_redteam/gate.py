"""Release gate: a candidate model may not be easier to evade than production.

    python -m fraud_redteam.gate --candidate results/metrics.json --variant call_signal_adv \
        --production baselines/production_metrics.json

Exits with status 1 when the gate fails, so CI blocks the release.
"""
import argparse
import json
import sys

# Placeholder tolerances: agree the real values with fraud operations and model risk.
MAX_EVASION_INCREASE = 0.02
MAX_RECALL_DROP = 0.01


def check(candidate: dict, production: dict, budget: int = 10) -> list[str]:
    key = f"evasion_rate_b{budget}"
    failures = []
    if candidate[key] > production[key] + MAX_EVASION_INCREASE:
        failures.append(f"{key}: candidate {candidate[key]:.3f} > production "
                        f"{production[key]:.3f} + {MAX_EVASION_INCREASE}")
    if candidate["recall_at_alert_rate"] < production["recall_at_alert_rate"] - MAX_RECALL_DROP:
        failures.append(f"recall_at_alert_rate: candidate {candidate['recall_at_alert_rate']:.3f} < "
                        f"production {production['recall_at_alert_rate']:.3f} - {MAX_RECALL_DROP}")
    return failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", default="results/metrics.json")
    ap.add_argument("--variant", default="call_signal_adv")
    ap.add_argument("--production", default="baselines/production_metrics.json")
    ap.add_argument("--budget", type=int, default=10)
    args = ap.parse_args(argv)

    candidate = json.load(open(args.candidate))[args.variant]
    production = json.load(open(args.production))
    failures = check(candidate, production, args.budget)
    if failures:
        print("RELEASE GATE FAILED")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print(f"Release gate passed for '{args.variant}'.")


if __name__ == "__main__":
    main()
