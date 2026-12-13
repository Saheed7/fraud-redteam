from fraud_redteam.gate import check

PROD = {"evasion_rate_b10": 0.55, "recall_at_alert_rate": 0.84}


def test_gate_passes_equal_or_better_model():
    assert check({"evasion_rate_b10": 0.50, "recall_at_alert_rate": 0.85}, PROD) == []


def test_gate_blocks_easier_to_evade_model():
    fails = check({"evasion_rate_b10": 0.90, "recall_at_alert_rate": 0.86}, PROD)
    assert len(fails) == 1 and "evasion_rate_b10" in fails[0]


def test_gate_blocks_recall_drop():
    fails = check({"evasion_rate_b10": 0.50, "recall_at_alert_rate": 0.70}, PROD)
    assert len(fails) == 1 and "recall" in fails[0]
