"""Frozen offline geometry weights at the qualified native BA boundary.

No model or torch import during bank I/O. Native caches stay immutable. This
adapter deliberately rejects reindexed buffers and requires offline consent:
the visual seed used to produce scores can contain full-route BA context.
"""
import hashlib,json
from pathlib import Path
import numpy as np

FIELDS=('point_ids','obs_frame','raw_uv','multiview','gyro','combined')


def capture_identity(capture):
    root=Path(capture);paths=[root/'traj_tum.txt',root/'run_stats.json']
    for folder in ('track_cache','query_points'):
        paths+=[root/folder/'manifest.json']+sorted((root/folder).glob('frame_*.npz'))
    if any(not p.is_file() for p in paths):raise ValueError('Incomplete native capture identity')
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def validate_native(metadata,arrays):
    if metadata.get('schema')!='vio-bench.native-track-geometry.v1' or set(arrays)!=set(FIELDS):raise ValueError('Strict native geometry schema required')
    if type(metadata.get('patches')) is not int or metadata['patches']<1 or metadata.get('GT_inputs') is not False:raise ValueError('Explicit patches and GT-free provenance required')
    available=metadata.get('available_after_s')
    if isinstance(available,bool) or not isinstance(available,(int,float)) or not np.isfinite(available):raise ValueError('Finite bank availability required')
    identity=metadata.get('source_capture_files')
    if not isinstance(identity,dict) or not identity:raise ValueError('Capture identity required')
    for name,digest in identity.items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts or not isinstance(digest,str) or len(digest)!=64:raise ValueError('Invalid capture identity')
    M=len(arrays['point_ids'])
    for key in ('point_ids','obs_frame'):
        a=arrays[key]
        if a.shape!=(M,) or a.dtype.kind not in 'iu' or np.any(a<0):raise ValueError('Integer native associations required')
    if len(set(zip(arrays['point_ids'].tolist(),arrays['obs_frame'].tolist())))!=M:raise ValueError('Duplicate native score association')
    if arrays['raw_uv'].shape!=(M,2) or not np.isfinite(arrays['raw_uv']).all():raise ValueError('Finite raw pixels required')
    if np.any(arrays['obs_frame']<=arrays['point_ids']//metadata['patches']):raise ValueError('Only post-source target scores allowed')
    for key in ('multiview','gyro','combined'):
        q=arrays[key]
        if q.shape!=(M,) or not np.isfinite(q).all() or np.any(q<=0) or np.any(q>1):raise ValueError('Positive precision multipliers required')
    if not np.array_equal(arrays['combined'],np.minimum(arrays['multiview'],arrays['gyro'])):raise ValueError('Combined native policy mismatch')


def save_native_bank(path,metadata,arrays):
    validate_native(metadata,arrays)
    with Path(path).open('xb') as stream:np.savez_compressed(stream,**arrays,metadata_json=np.array(json.dumps(metadata,allow_nan=False)))


class NativeBank:
    def __init__(self,path,capture,variant,*,offline=False):
        if not offline:raise ValueError('Explicit offline geometry acknowledgement required')
        if variant not in ('control','multiview','gyro','combined'):raise ValueError('Unknown native geometry variant')
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(FIELDS)|{'metadata_json'}:raise ValueError('Strict native geometry fields required')
            self.metadata=json.loads(str(z['metadata_json']));self.arrays={k:z[k].copy() for k in FIELDS}
        validate_native(self.metadata,self.arrays)
        if capture_identity(capture)!=self.metadata['source_capture_files']:raise ValueError('Native capture identity mismatch')
        self.variant=variant;self.patches=self.metadata['patches']
        self.index={key:i for i,key in enumerate(zip(self.arrays['point_ids'].tolist(),self.arrays['obs_frame'].tolist()))}
        self.changed=set()
        self.summary=dict(scope='offline frozen cross-fit weights; baseline seed can contain full-route context',
            variant=variant,requests=0,matched_rows=0,downweighted_rows=0,unique_downweighted_observations=0,
            unknown_rows=0,query_rows=0,coordinate_mismatch_rows=0,raw_targets_mutated=False,
            available_after_s=self.metadata['available_after_s'],event_counts_are_independent_samples=False)
        for value in self.arrays.values():value.flags.writeable=False

    def lookup(self,points,sources,targets,xy):
        points=np.asarray(points);sources=np.asarray(sources);targets=np.asarray(targets);xy=np.asarray(xy)
        n=len(points)
        if any(a.shape!=(n,) or a.dtype.kind not in 'iu' or np.any(a<0) for a in (points,sources,targets)) or xy.shape!=(n,2) or not np.isfinite(xy).all():raise ValueError('Integer rows and finite native raw pixels required')
        if np.any(points//self.patches!=sources):raise ValueError('Point/source frame association mismatch')
        q=np.ones(n);self.summary['requests']+=n
        for i,key in enumerate(zip(points.tolist(),targets.tolist())):
            if targets[i]==sources[i]:self.summary['query_rows']+=1;continue
            row=self.index.get(key)
            if row is None:self.summary['unknown_rows']+=1;continue
            if np.max(np.abs(xy[i]-self.arrays['raw_uv'][row]))>1e-3:self.summary['coordinate_mismatch_rows']+=1;continue
            self.summary['matched_rows']+=1
            if self.variant!='control':q[i]=self.arrays[self.variant][row]
            if q[i]<1:self.changed.add(key);self.summary['downweighted_rows']+=1
        self.summary['unique_downweighted_observations']=len(self.changed)
        return q

    def weights(self,slam,ii,jj,kk,targets):
        import torch
        indices=slam.tstamps_[:slam.n].detach().cpu().numpy()
        if not np.array_equal(indices,np.arange(slam.n)):raise ValueError('Reindexed native buffer unsupported for frozen geometry bank')
        cpu=lambda x:x.detach().cpu().numpy()
        q=self.lookup(cpu(kk),cpu(ii),cpu(jj),cpu(targets[0]))
        return torch.as_tensor(q,device=targets.device,dtype=targets.dtype)


def configure(slam,args):
    path=getattr(args,'native_geometry_bank',None)
    if not path:return
    if (args.tracker!='cached' or args.track_filter!='common' or args.rgbd_depth_observations!='tracked'
        or getattr(args,'track_coordinate_config',None) or getattr(args,'graph_imu_config',None)
        or getattr(args,'graph_gyro_config',None) or getattr(args,'track_image_refine',False)):
        raise ValueError('Native geometry needs standard cached/common/tracked BA without another coordinate/graph adapter')
    capture=Path(args.cache_in).resolve().parent
    if Path(args.points_in).resolve().parent!=capture:raise ValueError('Queries/tracks must belong to the same capture')
    bank=NativeBank(path,capture,args.native_geometry_variant,offline=args.allow_offline_geometry)
    if bank.patches!=slam.M:raise ValueError('Geometry bank patch-count mismatch')
    bank.components=args.native_geometry_components;bank.summary['components']=bank.components
    slam.native_geometry=bank;slam.frontend_stats['native_geometry']=bank.summary
