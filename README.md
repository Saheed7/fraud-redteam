# fraud-redteam

**Red-teaming a transaction fraud model against AI agents that learn its blind spots.**

Companion code for the Medium article *"Your Fraud Model Has a New Adversary: AI Agents That Learn Its Blind Spots"* ([https://medium.com/@kayodesaheed/your-fraud-model-has-a-new-adversary-ai-agents-that-learn-its-blind-spots-7f7af191f0c3]).

An XGBoost fraud model can score well on a held-out set (PR-AUC 0.90) and still be trivially evadable. This repo:

1. generates synthetic payments where most fraud is **authorized push payment (APP) fraud**, so device and velocity signals look clean;
2. attacks the trained model with a **black-box evasion agent** that only changes features a scammer can control cheaply (amount splitting, timing, payee warm-up, memo text);
3. measures the **evasion rate** at two query budgets and tests two defenses (adversarial training, an out-of-band call signal);
4. builds **probing features** that detect the attack from the attempt log, the way an IDS detects a port scan;
5. logs every variant to **MLflow** and blocks releases in **GitHub Actions** when a candidate is easier to evade than production.

> All data is synthetic and every result is reproducible with fixed seeds. Treat the numbers as a demonstration of method, not a benchmark.

## Results

Full run: 200,000 synthetic payments, 1% fraud, alert threshold at the top 1% of scores, 200 caught frauds attacked per model.

| Model | PR-AUC | Recall at top 1% | Evasion rate (10 queries) | Evasion rate (50 queries) |
|---|---|---|---|---|
| Baseline | 0.900 | 83.3% | 100.0% | 100.0% |
| Baseline + adversarial training | 0.878 | 80.1% | 58.5% | 77.0% |
| + call signal | 0.922 | 84.7% | 99.5% | 100.0% |
| + call signal + adversarial training | 0.904 | 83.8% | 55.0% | 69.5% |

What it shows:

- **High accuracy is not robustness.** The baseline was evaded on every sampled case within 10 queries.
- **Adversarial training buys time, not safety.** It roughly halves evasion at a small budget, the attacker recovers much of it with a larger one, and clean PR-AUC drops about two points.
- **A strong new feature is not a defense on its own.** The call signal improves accuracy but barely changes evasion.

Raw numbers are in [`results/`](results/).

## The red-team loop

![Red-team release loop](docs/red_team_loop.png)

Every candidate is attacked before release. The CI gate fails if the candidate's evasion rate rises more than 2 points, or its recall drops more than 1 point, against the production baseline (placeholder tolerances: set them with your fraud and model risk teams).

## Project structure

```
fraud-redteam/
├── src/fraud_redteam/
│   ├── data.py         # synthetic payments: APP fraud vs account takeover, CHEAP vs HARD features
│   ├── model.py        # XGBoost training, alert threshold, PR-AUC and recall
│   ├── attack.py       # black-box greedy evasion agent and evasion-rate metric
│   ├── probing.py      # session features that expose probing (attempts, declines, amount variation)
│   ├── experiment.py   # runs all variants, logs to MLflow, writes results/
│   └── gate.py         # robustness release gate used in CI
├── tests/              # unit tests for data, attack, probing and the gate
├── baselines/production_metrics.json   # metrics of the "production" model the gate compares against
├── results/            # metrics.json, results.csv, results.md from the full run
├── docs/red_team_loop.png
└── .github/workflows/ci.yml            # tests → quick red-team run → release gate
```

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/<Saheed7>/fraud-redteam.git
cd fraud-redteam
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

pytest -q                                          # unit tests (seconds)
python -m fraud_redteam.experiment                 # full experiment (about 1 minute)
python -m fraud_redteam.experiment --quick         # small run (about 15 seconds)
python -m fraud_redteam.gate --candidate results/metrics.json --variant call_signal_adv
```

Browse the runs in the MLflow UI:

```bash
mlflow ui          # then open http://127.0.0.1:5000
```

Useful options for `experiment`: `--n`, `--samples`, `--budgets 5 10 50`, `--alert-rate 0.005`, `--variants baseline call_signal_adv`. Run `python -m fraud_redteam.experiment -h` for the full list.

## How the attack works

The agent receives one fraudulent payment that the model already flags. Each query it applies one realistic change, keeps it if the fraud score drops, and stops when the payment falls under the alert threshold. It must still move at least 25% of the original amount. It sees only the model's output, like a real attacker probing a bank's payment flow.

**Evasion rate at budget B** = the share of caught fraud the agent turns into missed fraud within B queries.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request:

1. unit tests;
2. a quick train-and-attack run of the candidate model (`--quick`);
3. the release gate against `baselines/production_metrics.json`.

The baseline was produced by the same quick run, so the gate passes on `main`. Change the model or features and the gate tells you whether the change made it easier to evade.

## Model risk context

In April 2026 the Fed, OCC and FDIC replaced SR 11-7 with revised model risk guidance ([OCC Bulletin 2026-13](https://www.occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html)). An evasion-rate test is one concrete form of outcomes analysis against the threat a fraud model actually faces. This is not legal or compliance advice.

## Limitations

Synthetic data, a simple greedy attacker, and a single-transaction model. Real systems add rules, analysts and network data that change these numbers. Contributions with stronger attackers (surrogate models, LLM planners) or graph features are welcome.

## Author

Yakub Kayode Saheed, Data Scientist, Machine Learning/AI Engineer GitHub: @Saheed7 · Docker Hub: kayodenet · MLflow experiments · Google Scholar: https://scholar.google.com/citations?user=faYh6iIAAAAJ · Medium:(https://medium.com/@kayodesaheed

## License

MIT. See [LICENSE](LICENSE).
