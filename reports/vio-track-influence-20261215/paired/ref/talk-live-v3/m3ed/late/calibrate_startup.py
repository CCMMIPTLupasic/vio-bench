"""Past-only initial gyro mean/noise; no GT or route angular rates."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-tight-gyro-20261207'
def calibrate(t,w):
 mask=(t>=0)&(t<4);t=t[mask];w=w[mask];dt=float(np.median(np.diff(t)));assert len(t)>=100 and np.max(np.diff(t))<2*dt
 rows=[];densities=[w.std(axis=0)*np.sqrt(dt)]
 for tau in [.02,.04,.08,.16]:
  n=int(round(tau/dt));m=len(w)//n;block=w[:m*n].reshape(m,n,3).mean(1);allan=np.sqrt(.5*np.mean(np.diff(block,axis=0)**2,axis=0));density=allan*np.sqrt(n*dt);rows.append(dict(tau_s=n*dt,blocks=m,allan_rad_s=allan.tolist(),density_rad_s_sqrtHz=density.tolist()));densities.append(density)
 block=np.array([w[(t>=a)&(t<a+.5)].mean(0) for a in np.arange(0,4,.5)]);se=block.std(axis=0,ddof=1)/np.sqrt(len(block));sigma=2*float(se.max());density=float(np.max(densities))
 return dict(gyro_bias_rad_s=w.mean(0).tolist(),gyro_density=density,gyro_bias_sigma=sigma,rotation_floor_rad=0.,noise=dict(gyro_bias_walk=.0003,gyro_density=density),bias_available_after_s=4.,diagnostics=dict(samples=len(w),dt_s=dt,raw_std_rad_s=w.std(0).tolist(),block0p5_mean_SE_rad_s=se.tolist(),Allan=rows),limits='Short stationary interval: conservative empirical white density and blockmean uncertainty, not full Allan noise model. No temperature, noGT. Biaswalk retainednominal, not inferredfrom4s.')
def main():
 p=ROOT/'results/baseline-suite-20261127/m3ed-error-components/inputs/imu-full.npz';z=np.load(p);d=calibrate(z['timestamp_ns']*1e-9,z['omega']);d['input_SHA256']=hashlib.sha256(p.read_bytes()).hexdigest();(OUT/'gyro-startup-calibration.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
if __name__=='__main__':main()
