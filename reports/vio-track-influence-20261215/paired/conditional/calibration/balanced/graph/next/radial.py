from pathlib import Path
src=Path('../tools/native_joint/joint_packet.py').read_text().replace('from .packet_scale','from tools.native_joint.packet_scale')
src=src.replace('def _solve(packet, gyro, rows, K, T, gain, start, noise):','def _solve(packet, gyro, rows, K, T, gain, start, noise, weights):').replace('w = min(1., noise.max_tracks/n)','w = weights * min(1., noise.max_tracks/n)')
src=src.replace('gain = float(np.median(ratios[keep]))','''selected=rows[keep]
                r2=np.mean([np.sum(((selected[:,s:s+2]-K[:2,2])/np.diag(K)[:2])**2,axis=1) for s in (2,4)],axis=0)
                weights=(1+r2)**(-exponent)
                if sector:weights=1./(1.+r2**4)
                weights/=weights.mean()
                values=ratios[keep]
                idx=np.argsort(values)
                c=np.cumsum(weights[idx])-.5*weights[idx]
                gain=float(np.interp(len(values)/2,c,values[idx])) if use_median else float(np.median(values))''')
src=src.replace('dx = _solve(packet, gyro, rows[keep], K, T, gain, start, noise)','dx = _solve(packet, gyro, rows[keep], K, T, gain, start, noise,weights if linear else np.ones(count))')
Path('radial_solver.py').write_text(src)
