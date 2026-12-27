import numpy as np
import pytest
from .online_metrics import audit, position_error


def test_audit_separates_paced_delay_and_unpaced_capacity():
    k = np.arange(6)
    t = .1*k
    d = 10.+t
    pose = np.column_stack((t, t, t*0, t*0, t*0, t*0, t*0, t*0+1))
    arrival = np.column_stack((t, d, d+.005, d+.015))
    confirmed = np.column_stack((pose, k, d+.030))
    now = np.column_stack((pose[3:], k[3:], t[:3], d[3:], d[3:]+.001))
    out = audit(arrival, confirmed, paced=True, preview=now)
    assert out["delay_ms"]["p95"] == pytest.approx(30.)
    assert out["preview"]["delay_ms"]["p95"] == pytest.approx(1.)
    assert out["preview"]["horizon_ms"]["p95"] == pytest.approx(300.)
    assert "stream_fps" not in out
    assert audit(arrival, confirmed, paced=False)["stream_fps"] == pytest.approx(6/.525)
    now[0, 9] = now[0, 0]
    with pytest.raises(ValueError):
        audit(arrival, confirmed, paced=True, preview=now)
    with pytest.raises(ValueError):
        audit(arrival, np.delete(confirmed, 1, 0), paced=True)


def test_matching_uses_closest_sample_once_without_rescaling():
    t = np.arange(4)
    est = np.column_stack((t, t, t*0, t*0, t*0, t*0, t*0, t*0+1))
    gt = np.vstack((est[:, :4], [.04, 100., 0, 0]))
    assert position_error(est, gt, np.zeros(3)) == dict(matched=4, ape_rmse_m=0.)
    gt[:, 1] *= 2
    assert position_error(est, gt, np.zeros(3))["ape_rmse_m"] > 1.


def test_forecast_diagnostic_compares_to_holding_one_pose_on_identical_times():
    k = np.arange(8)
    t = .1*k
    d = 10.+t
    pose = np.column_stack((t, t*t, t*0, t*0, t*0, t*0, t*0, t*0+1))
    arrival = np.column_stack((t, d, d+.005, d+.015))
    confirmed = np.column_stack((pose, k, d+.030))
    now = np.column_stack((pose[3:], k[3:], t[:-3], d[3:], d[3:]+.001))
    result = audit(arrival, confirmed, paced=True, preview=now, gt=pose, lever=np.zeros(3))
    early = result["preview"]
    assert early["matched"] == early["hold"]["matched"] == early["confirmed"]["matched"] == 5
    assert early["ape_rmse_m"] == early["confirmed"]["ape_rmse_m"] == 0.
    assert early["hold"]["ape_rmse_m"] > .05
    assert early["corrections"]["prediction"]["position_m"]["max"] == 0.
    assert early["corrections"]["hold"]["position_m"]["p50"] == pytest.approx(.21)
    now[0, 10] -= .1
    with pytest.raises(ValueError):
        audit(arrival, confirmed, paced=True, preview=now)
