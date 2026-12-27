from ranges import Remote,source
import h5py,numpy as np
r=Remote(source('car_forest_tree_tunnel')+'_data.h5')
with h5py.File(r,'r') as a:
    c=a['prophesee/left/calib']
    assert c['distortion_model'][()].decode()=='radtan'
    intr=c['intrinsics'][:];dist=c['distortion_coeffs'][:]
    T=a['ovc/imu/calib/T_to_prophesee_left'][:]
    ts=a['ovc/ts'][:][::3]
    assert r.etag.strip('"')=='702004cd3310af2a6dea6fab00ad9fb2-6321'
    np.savez('inputs/calibration',intr=intr,dist=dist,T=T,ts=ts)
    print(intr,dist,ts[:4],r.bytes)
