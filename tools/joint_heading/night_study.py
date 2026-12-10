"""Bounded, resumable CPU Monte Carlo for the latent angular model.

No inference, network, datasets or GPU. Fixed controls and sensitivity models;
synthetic truth is passed only to scoring, never to the estimator.
Run with a frozen copy of this module and angular_joint.py for overnight work.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from .angular_joint import AngularConfig, fit_angular, interval_blocks

CASES=('matched','gyro_only','visual_only','fast_bias','independent_outliers','weak_excitation')
MODELS=('visual','gyro','joint','dual','dual_broad','dual_robust','dual_quality')


def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def generate(case,seed,n=120):
    """Independent heading noise; integrated piecewise-constant drift/bias."""
    if case not in CASES:raise ValueError('Unknown case')
    rng=np.random.default_rng(seed);t=np.arange(n+1)*.25
    psi=.03*t+.2*np.sin(.4*t)+.05*np.sin(1.7*t)
    if case=='weak_excitation':psi=.03*t
    B=interval_blocks(t,5.);count=B.shape[1]
    def process(sigma,walk):
        return rng.normal(0,sigma)+np.r_[0.,np.cumsum(rng.normal(0,walk*np.sqrt(5.),count-1))]
    b=process(.003,.003 if case=='fast_bias' else .0003)
    d=process(.003,.001)
    if case=='gyro_only':d[:]=0
    if case=='visual_only':b[:]=0
    k=float(rng.normal(0,.05))
    if case=='visual_only':k=0.
    qv=np.ones(n);qg=np.ones(n)
    if case=='independent_outliers':
        qv[rng.random(n)<.05]=1/401.
        qg[rng.random(n)<.05]=1/101.
    sv=.01;sg=.001
    v=psi[1:]+np.cumsum(B@d)+rng.normal(0,sv/np.sqrt(qv))
    g=(1+k)*np.diff(psi)+B@b+rng.normal(0,sg/np.sqrt(qg))
    # External quality here is supplied by the synthetic noise generator. This
    # is a controlled upper bound, not a CT3 confidence experiment.
    obs=dict(times=t,visual=v,gyro=g,visual_sigma=sv,gyro_sigma=sg,
             visual_quality=qv,gyro_quality=qg)
    truth=dict(heading=psi,bias=b,gain=k)
    return obs,truth


def model_config(model):
    if model in ('visual','gyro'):return None
    settings=dict(visual_drift_sigma=None if model=='joint' else .003,max_irls=40,covariance_points=12)
    if model=='dual_broad':settings.update(visual_drift_sigma=.01,visual_drift_walk=.003)
    if model=='dual_robust':settings['student_t_df']=4.
    return AngularConfig(**settings)


def estimate(obs,model):
    if model=='visual':return dict(success=True,within_physical_bounds=True,heading=np.r_[0.,obs['visual']])
    if model=='gyro':return dict(success=True,within_physical_bounds=True,heading=np.r_[0.,np.cumsum(obs['gyro'])])
    kwargs={k:v for k,v in obs.items() if not k.endswith('quality')}
    if model=='dual_quality':kwargs.update(visual_quality=obs['visual_quality'],gyro_quality=obs['gyro_quality'])
    return fit_angular(**kwargs,cfg=model_config(model),visual_mode='heading')


def support_preflight():
    ledger=[]
    for label,cutoff in [('all_zero',20),('unsupported_prefix',10)]:
        q=np.ones(20);q[:cutoff]=0.
        try:
            fit_angular(np.arange(21)*.25,np.zeros(20),np.zeros(20),.01,.001,
                AngularConfig(estimate_gain=False),visual_mode='heading',visual_quality=q,gyro_quality=q)
        except ValueError as error:
            ledger.append(dict(case=label,expected_rejection=True,message=str(error)))
        else:raise RuntimeError('Unsupported angular system accepted: '+label)
    return ledger


def score(result,truth):
    error=result['heading']-truth['heading']
    row=dict(success=bool(result['success']),within_physical_bounds=bool(result['within_physical_bounds']),
             heading_rmse_deg=float(np.degrees(np.sqrt(np.mean(error**2)))),
             endpoint_error_deg=float(np.degrees(error[-1])))
    if 'covariance' in result:
        frames=result['heading_covariance_frames'];variance=np.diag(result['covariance'])[:len(frames)]
        row.update(coverage95=float(np.mean(np.abs(error[frames])<=1.96*np.sqrt(variance))),
                   endpoint_sigma_deg=float(np.degrees(result['heading_end_sigma'])),
                   endpoint_covered95=bool(abs(error[-1])<=1.96*result['heading_end_sigma']),
                   bias_rmse_mrad_s=float(1000*np.sqrt(np.mean((result['bias']-truth['bias'])**2))),
                   gain_error=float(result['gain']-truth['gain']))
    return row


def run_trial(case,seed,n=120):
    obs,truth=generate(case,seed,n);rows=[]
    for model in MODELS:
        start=time.monotonic()
        try:row=score(estimate(obs,model),truth)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            row=dict(success=False,within_physical_bounds=False,error=type(error).__name__+': '+str(error))
        rows.append(dict(model=model,wall_s=time.monotonic()-start,**row))
    return dict(case=case,seed=seed,models=rows)


def summarize(trials):
    rows=[]
    for case in CASES:
        for model in MODELS:
            data=[r for t in trials if t['case']==case for r in t['models'] if r['model']==model]
            if not data:continue
            accepted=[r for r in data if r['success'] and r['within_physical_bounds']]
            row=dict(case=case,model=model,attempted=len(data),qualified=len(accepted),failed=len(data)-len(accepted))
            # Report both all finite outputs and qualified-only metrics: failed
            # solvers must not disappear from the headline comparison.
            for scope,group in [('finite',data),('qualified',accepted)]:
                for key in ('heading_rmse_deg','coverage95','endpoint_covered95','endpoint_sigma_deg','bias_rmse_mrad_s'):
                    values=[r[key] for r in group if key in r]
                    if values:row[scope+'_'+key]=float(np.mean(values))
            rows.append(row)
    return rows


def run_batch(out,seeds=500,max_seconds=21600.,n=120):
    if type(seeds) is not int or not 1<=seeds<=1000 or not 0<=max_seconds<=21600 or not 20<=n<=1000:
        raise ValueError('Bounded seeds, duration and sample count required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);jobs=out/'trials';jobs.mkdir(exist_ok=True)
    here=Path(__file__).parent
    manifest=dict(schema=1,seeds=seeds,cases=CASES,models=MODELS,n=n,
        max_seconds=max_seconds,threads=2,GPU_jobs=0,network_calls=0,
        scope='Synthetic scalar-heading model, not dataset APE or full VIO',
        configs={model:asdict(model_config(model)) if model_config(model) is not None else None for model in MODELS},
        thread_environment={name:os.environ.get(name) for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
        deadline_scope='checked between bounded trials; may exceed by one trial',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (here/'angular_joint.py',Path(__file__))})
    path=out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(manifest)):
        raise ValueError('Resume protocol/source mismatch')
    atomic_json(path,manifest);start=time.monotonic();done=[];state='complete'
    # A previous time-limit receipt must never look like completion of the
    # currently resumed invocation. Trial files themselves remain immutable.
    (out/'complete.json').unlink(missing_ok=True)
    atomic_json(out/'support-preflight.json',support_preflight())
    atomic_json(out/'progress.json',dict(pid=os.getpid(),state='running',completed=0,total=seeds*len(CASES),wall_s=0.))
    # Alternate cases within each seed so a time limit does not omit hard cases.
    for seed in range(seeds):
        for case in CASES:
            target=jobs/('%04d-%s.json'%(seed,case))
            if target.exists():done.append(json.loads(target.read_text()));continue
            if time.monotonic()-start>=max_seconds:state='time_limit';break
            trial=run_trial(case,seed,n);atomic_json(target,trial);done.append(trial)
            atomic_json(out/'progress.json',dict(pid=os.getpid(),state='running',completed=len(done),total=seeds*len(CASES),wall_s=time.monotonic()-start,last_case=case,last_seed=seed))
            if len(done)%30==0:atomic_json(out/'summary.json',summarize(done))
        if state=='time_limit':break
    atomic_json(out/'summary.json',summarize(done))
    receipt=dict(pid=os.getpid(),state=state,completed=len(done),total=seeds*len(CASES),wall_s=time.monotonic()-start)
    atomic_json(out/'progress.json',receipt);atomic_json(out/'complete.json',receipt)
    lines=['# CPU angular study: '+state,'','Synthetic trials; no claim of dataset APE improvement.','',
           'Quality is supplied by the synthetic generator, not measured CT3 confidence.',
           'Covariance is a conditional Gauss–Newton approximation; robust coverage is empirical.',
           '','| Case | Model | Qualified / attempted | RMSE deg, finite | Endpoint 95% coverage |',
           '|---|---|---:|---:|---:|']
    for row in summarize(done):
        lines.append('| {case} | {model} | {qualified}/{attempted} | {rmse} | {coverage} |'.format(**row,
            rmse=('%.4f'%row['finite_heading_rmse_deg']) if 'finite_heading_rmse_deg' in row else '—',
            coverage=('%.3f'%row['finite_endpoint_covered95']) if 'finite_endpoint_covered95' in row else '—'))
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--seeds',type=int,default=500);p.add_argument('--max-seconds',type=float,default=21600.)
    p.add_argument('--samples',type=int,default=120)
    a=p.parse_args();print(json.dumps(run_batch(a.out,a.seeds,a.max_seconds,a.samples)),flush=True)


if __name__=='__main__':main()
