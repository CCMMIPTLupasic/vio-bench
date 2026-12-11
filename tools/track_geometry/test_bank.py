import numpy as np
import pytest
from tools.joint_heading.test_solver import synthetic
from tools.joint_heading.packet import validate
from tools.joint_heading.config import Config
from tools.track_geometry.bank import packet_hash,make_bank,apply_bank,save_bank,load_bank
from tools.track_geometry.policy import Policy,precision_weight


def test_precision_policy_is_bounded_and_unavailable_remains_unchanged():
    p=Policy()
    assert precision_weight(None,p)==1.
    assert precision_weight(0.,p)==1.
    assert p.min_precision<=precision_weight(10000.,p)<precision_weight(9.,p)<1.


def test_score_bank_preserves_raw_tracks_and_scales_whole_observation_once(tmp_path):
    packet=synthetic();M=len(packet.uv);q=np.ones(M);q[~packet.is_query]=.25
    bank=make_bank(packet,q,np.ones(M));save_bank(tmp_path/'scores.npz',bank);bank=load_bank(tmp_path/'scores.npz')
    weighted=apply_bank(packet,bank,'multiview',Config(),at_time_s=packet.timestamps_s[-1])
    np.testing.assert_equal(weighted.uv,packet.uv);np.testing.assert_equal(weighted.confidence,packet.confidence)
    np.testing.assert_allclose(weighted.rho_precision,packet.rho_precision*q)
    target=np.flatnonzero(~packet.is_query)[0]
    np.testing.assert_allclose(weighted.pixel_covariance[target],np.eye(2)*Config().pixel_sigma**2/.9/.25)
    assert not weighted.uv.flags.writeable
    with pytest.raises(ValueError,match='future|available'):
        weighted.prefix(2)


def test_future_bank_and_wrong_packet_cannot_change_observations():
    packet=synthetic();q=np.where(packet.is_query,1.,.2);bank=make_bank(packet,q,q)
    early=apply_bank(packet,bank,'combined',Config(),at_time_s=packet.timestamps_s[2])
    assert set(early.data)==set(packet.data)
    for key in packet.data:np.testing.assert_equal(early.data[key],packet.data[key])
    arrays={k:v.copy() for k,v in packet.data.items()};arrays['uv'][-1]+=[.01,0];other=validate(arrays,dict(packet.metadata))
    assert packet_hash(other)!=packet_hash(packet)
    with pytest.raises(ValueError,match='packet|association'):
        apply_bank(other,bank,'combined',Config(),at_time_s=packet.timestamps_s[-1])


def test_full_route_seed_availability_is_retained_by_window_bank():
    p=synthetic();end=float(p.timestamps_s[-1]+20)
    p=validate(dict(p.data),dict(p.metadata,seed_available_after_s=end))
    q=np.where(p.is_query,1.,.2);bank=make_bank(p,q,q)
    assert bank['metadata']['prediction_time_s']==end
    assert np.all(bank['available_after_s']>=end)
    early=apply_bank(p,bank,'combined',Config(),at_time_s=p.timestamps_s[-1])
    assert set(early.data)==set(p.data)
