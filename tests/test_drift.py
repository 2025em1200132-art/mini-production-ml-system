"""Drift check tests."""
import json

from monitoring.drift import _psi, compare, inject_drift


def test_psi_zero_for_identical_distributions():
    assert _psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0


def test_no_alert_on_same_distribution_but_alert_on_injected_drift(artifact_dir, fake_splits):
    _, _, test = fake_splits
    profile = json.loads((artifact_dir / "reference_profile.json").read_text())
    same = compare(profile, test)
    assert (same.loc[same["feature"].isin(["amount", "account_age_days"]), "status"] == "OK").all()
    drifted = compare(profile, inject_drift(test)).set_index("feature")
    assert drifted.loc["account_age_days", "status"] == "ALERT"
    assert drifted.loc["payment_method", "status"] == "ALERT"
