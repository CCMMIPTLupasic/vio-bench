"""CPU temporal diagnostics of CT3-minus-image offsets, never tracker truth."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def load_records(path):
    paths=sorted(Path(path).glob('prediction-*.npz')) if Path(path).is_dir() else [Path(path)]
    rows=[];hashes={}
    for file in paths:
        hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
        with np.load(file,allow_pickle=False) as z:
            if str(z['schema'])!='vio-bench.coordinate.v1':raise ValueError('Unsupported coordinate observation schema')
            n=len(z['point_ids'])
            for i in range(n):
                rows.append(dict(point=int(z['point_ids'][i]),source=int(z['source_frames'][i]),
                    target=int(z['target_frames'][i]),prediction=int(z['prediction_frames'][i]),
                    raw=z['raw_xy'][i],image_xy=z['image_xy'][i],accepted=bool(z['accepted'][i])))
    return rows,hashes


def temporal_report(records,*,min_observations=5,permutations=200,seed=20261210):
    if type(min_observations) is not int or min_observations<5 or type(permutations) is not int or not 0<=permutations<=10000:
        raise ValueError('At least5observations and0..10000permutations required')
    first={};sources={};accepted=0
    for row in sorted(records,key=lambda r:(r['prediction'],r['target'],r['point'])):
        if not row['accepted']:continue
        accepted+=1
        point,source,target,prediction=[row[k] for k in ('point','source','target','prediction')]
        if any(int(v)!=v or v<0 for v in (point,source,target,prediction)) or not source<target<prediction:
            raise ValueError('Noncausal observation identity')
        raw=np.asarray(row['raw'],float);image=np.asarray(row['image_xy'],float)
        if raw.shape!=(2,) or image.shape!=(2,) or not np.isfinite(raw).all() or not np.isfinite(image).all():
            raise ValueError('Accepted image observation must be finite')
        if point in sources and sources[point]!=source:raise ValueError('Point id changed source frame')
        sources[point]=source;key=(point,target)
        if key in first:
            old=first[key]
            if old['prediction']==prediction and (np.max(np.abs(old['raw']-raw))>1e-5 or np.max(np.abs(old['image_xy']-image))>1e-5):
                raise ValueError('Conflicting first observation')
            continue
        first[key]=dict(prediction=prediction,raw=raw,image_xy=image,delta=image-raw)
    tracks={}
    for (point,target),row in first.items():tracks.setdefault(point,[]).append((target,row['delta'],row['prediction']))
    series=[]
    for point,values in tracks.items():
        values.sort(key=lambda r:r[0]);frames=np.array([v[0] for v in values]);delta=np.array([v[1] for v in values])
        admissions=np.array([v[2] for v in values])
        pairs=np.diff(frames)==1
        if len(values)>=min_observations and pairs.sum()>=2:series.append((point,frames,delta,pairs,admissions))
    def correlation(x,y):
        denom=np.sqrt(np.sum(x*x)*np.sum(y*y))
        return float(np.sum(x*y)/denom) if denom>1e-20 else 0.
    lag=[];centered=[];prediction=[];null=[];rng=np.random.default_rng(seed)
    unavailable=0;scored_observations=0
    for point,frames,delta,pairs,admissions in series:
        a=delta[:-1][pairs];b=delta[1:][pairs];mean=delta.mean(0)
        lag.append(correlation(a,b));centered.append(correlation(a-mean,b-mean))
        available=admissions[3:]>=np.max(admissions[:3])
        unavailable+=int((~available).sum())
        future=delta[3:][available];prior=delta[:3].mean(0)
        if len(future)>=2:
            scored_observations+=len(future)
            prediction.append([np.mean(np.sum(future**2,axis=1)),np.mean(np.sum((future-prior)**2,axis=1))])
    for _ in range(permutations):
        values=[]
        for point,frames,delta,pairs,admissions in series:
            shuffled=delta[rng.permutation(len(delta))];mu=shuffled.mean(0)
            values.append(correlation(shuffled[:-1][pairs]-mu,shuffled[1:][pairs]-mu))
        if values:null.append(float(np.mean(values)))
    means=np.mean(prediction,axis=0) if prediction else [None,None]
    return dict(schema=1,GPU_jobs=0,input_rows=len(records),accepted_rows=accepted,
        unique_observations=len(first),future_revisions_ignored=accepted-len(first),
        eligible_tracks=len(series),adjacent_pairs=sum(int(x[3].sum()) for x in series),
        min_observations=min_observations,lag_units='consecutive selected-camera frame indices, not a fixed duration',
        lag1=float(np.mean(lag)) if lag else None,demeaned_lag1=float(np.mean(centered)) if centered else None,
        time_permutation_mean=float(np.mean(null)) if null else None,permutations=permutations,seed=seed,
        prediction=dict(zero_mse=None if means[0] is None else float(means[0]),
                        first3_mean_mse=None if means[1] is None else float(means[1]),
                        scored_tracks=len(prediction),scored_observations=scored_observations,
                        unavailable_future_observations=unavailable),
        status='descriptive_support' if series else 'insufficient_support',
        scope='first-admitted image-confirmed offsets; not correspondence GT, calibrated uncertainty or VIO improvement',
        limits=['Shared source/target images and matcher errors may correlate.',
                'Only accepted image matches enter temporal statistics; selection bias remains.',
                'Raw neural tracks may use future window context; not end-to-end causal proof.'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--records',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--min-observations',type=int,default=5);ap.add_argument('--permutations',type=int,default=200)
    args=ap.parse_args();out=Path(args.out)
    if out.exists():raise ValueError('Temporal output must be new')
    rows,hashes=load_records(args.records)
    result=temporal_report(rows,min_observations=args.min_observations,permutations=args.permutations)
    result['input_sha256']=hashes;out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','eligible_tracks','unique_observations','GPU_jobs')},indent=2))


if __name__=='__main__':main()
