import pytest

from gaussaudit.calibration import calibrate_noise, compare_noise_thresholds


def test_noise_calibration_uses_sample_std():
    result = calibrate_noise([0.01, 0.02, 0.03])
    assert result["noise_mean_db"] == pytest.approx(0.02)
    assert result["noise_std_db"] == pytest.approx(0.01)
    assert result["old_max_threshold_db"] == pytest.approx(0.03)
    assert result["uncertainty_threshold_db"] == pytest.approx(0.04)


def test_threshold_comparison_reports_empirical_proxies():
    calibration = calibrate_noise([0.01, 0.02, 0.03])
    report = compare_noise_thresholds(calibration, [
        {"action": "strong", "effects_db": [0.05, 0.06]},
        {"action": "small-positive", "effects_db": [0.02, 0.03]},
        {"action": "mixed", "effects_db": [-0.01, 0.10]},
    ])
    assert report["old_false_reject_proxy_count"] == 1
    assert report["new_false_reject_proxy_count"] == 1
    assert report["old_false_accept_proxy_count"] == 0


def test_noise_rejects_invalid_values():
    with pytest.raises(ValueError):
        calibrate_noise([])
    with pytest.raises(ValueError):
        calibrate_noise([-0.1])
