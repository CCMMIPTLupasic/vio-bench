"""Replay a recorded three-frame update. Run from this folder with NumPy and SciPy."""
from pathlib import Path
import hashlib,json,numpy as np
from scipy.spatial.transform import Rotation
from tools.native_joint.joint_packet import JointStepper,PacketNoise,_support,_ray_weights,_weighted_median
from tools.native_joint.packet_scale import bridge,measure
from tools.native_joint.velocity_window import _prior
from tools.native_joint.run_online import parameters,stream_tuning

root=Path(__file__).resolve().parent
def check():
    lock=json.loads((root/'observer.lock.json').read_text())
    for name,digest in lock['files'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    profile=lock['profile']
    assert stream_tuning(profile)==lock['parameters']['stream_tuning']
    assert parameters(profile,{})==dict(iterations=4,window=10,patches=100,ba_iters=2,backward=False,anchor_lag=14)
    return lock

def sample():
    lock=check()
    with np.load(root/'tree_packet.npz') as data:a=dict(data)
    tuning=lock['parameters']['stream_tuning']
    noise=PacketNoise(anchor_distance=5.,cross_track_px=1.2,preferred_tracks=tuning['preferred_tracks'],ray_power=tuning['ray_power'])
    packet,rows,K,T=a['packet'],a['rows'],a['K'],a['T']
    gyro=Rotation.from_quat(a['gyro'])
    # Restore history up to the beginning of the packet, without reading future frames.
    model=JointStepper(K,T,noise,packet[0],keep_covariance=True)
    for k in ('position','scores','start'):setattr(model,k,a[k].copy())
    for k in ('offset','distance','stamp'):setattr(model,k,float(a[k]))
    before=bridge(packet,gyro) if model.scores[1]<model.scores[0] else packet
    _,ratio,parallax,cross=measure(before,rows,K,T)
    keep,n=_support(ratio,parallax,cross,noise)
    weights=_ray_weights(rows[keep],K,noise.ray_power)
    seed=_weighted_median(ratio[keep],weights)
    out,stats=model.step(packet,gyro,rows)
    # Compare against a saved independent execution of the same packet.
    np.testing.assert_allclose(out,a['out'],rtol=0,atol=1.e-9)
    np.testing.assert_allclose(stats,a['stats'],rtol=0,atol=1.e-9)
    np.testing.assert_allclose(model.covariance,a['cov'],rtol=0,atol=1.e-9)
    assert n==stats[2]
    length=lambda x:np.linalg.norm(np.diff(x,axis=0),axis=1).sum()
    print('Метки камеры, с',packet[:,0])
    print('KLT до отбора и после',len(rows),n)
    print('Начальная оценка коэффициента',round(float(seed),6))
    print('Приращение из совместной оптимизации',round(float(stats[-1]),6))
    print('Коэффициент после учёта накопленного дрейфа',round(float(stats[1]),6))
    print('Длина до коррекции, м',round(float(length(before[:,1:4])),6))
    print('Длина после коррекции, м',round(float(length(np.vstack([a["position"],out[:,1:4]]))),6))
    print('Допуск масштаба для окна скорости, %',round(float(100*np.sqrt(_prior(model.covariance,stats[1])[3,3])),3))
    return a,keep,ratio,parallax,cross,seed
if __name__=='__main__':sample()
