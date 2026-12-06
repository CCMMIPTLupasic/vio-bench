"""Private fixed-cache ablations for the authorized5h research window."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;OLD=Path.home()/'vb/depth-scale-trials-20261203'
assert not (H/'stage.json').exists(),'Do not modify an active stage'
POLICIES=('all','drop','late','no_residual','no_source','no_self','metric_consensus','point_budget','birth_only')
p=json.loads((OLD/'plan.json').read_text());(H/'plan.json').write_text(json.dumps(p,indent=2))
for f in OLD.glob('*.py'):
    if not (H/f.name).exists():shutil.copyfile(f,H/f.name)
shutil.copyfile(OLD/'common-gt.txt',H/'common-gt.txt')
proof={}
for c in p['cases']:
    case=c['key'];source=OLD/'jobs'/case/'drop'
    entry=(source/'entry.py').read_text();module=(source/'temporal_depth_birth_only.py').read_text()
    hook='        online.observe(k,float(t[k]),pair,time.perf_counter()-frame_clock,initialized=bool(slam.is_initialized))'
    assert entry.count(hook)==1
    entry=entry.replace(hook,'        from depth_policies import log_birth\n        log_birth(slam,k,float(t[k]),a.out)\n'+hook)
    hook='        L, invd, prior_gate = load(k)'
    assert entry.count(hook)==1
    entry=entry.replace(hook,hook+'\n        if hasattr(slam,"tracked_depth"):\n            slam.tracked_depth.research_input_frame = k\n            slam.tracked_depth.research_input_timestamp = float(t[k])')
    start=module.index('        with_birth = cpu(birth_weights) > 0')
    end=module.index('\n        target=torch.as_tensor',start)
    for policy in POLICIES:
        job=H/'jobs'/case/policy;job.mkdir(parents=True,exist_ok=True)
        assert not (job/'full').exists(),'Preserve earlier attempt'
        (job/'case.json').write_text(json.dumps(c,indent=2));(job/'entry.py').write_text(entry)
        hook='        from depth_policies import apply\n        accepted = apply(self,poses,patches,intrinsics,targets,ii,jj,kk,accepted,birth_weights,measurement,precision,pred,frame,'+repr(policy)+')'
        code=module[:start]+hook+module[end:]
        needle='        effective=torch.where(mask,prec*robust,torch.zeros_like(prec))'
        assert code.count(needle)==1
        code=code.replace(needle,needle+'\n        effective=effective*torch.as_tensor(self._research_precision_scale,device=pred.device,dtype=pred.dtype)')
        needle='    def flush_snapshot(self):\n'
        assert code.count(needle)==1
        code=code.replace(needle,needle+'        from depth_policies import flush_history\n        flush_history(self)\n')
        compile(code,str(job/'temporal_depth_birth_only.py'),'exec');(job/'temporal_depth_birth_only.py').write_text(code)
        oldsetup=json.loads((source/'setup.json').read_text());cmd=oldsetup['command']
        cmd[2]=str(H/'blocking_entry.py');cmd[5]=str(job/'entry.py')
        cmd[cmd.index('--out')+1]=str(job/'full')
        if policy=='birth_only':cmd[cmd.index('--rgbd-depth-observations')+1]='birth'
        setup=dict(case=case,variant=policy,command=cmd,sensors=oldsetup['sensors'],timing=oldsetup['timing'],parent=str(source/'setup.json'),config=dict(metric_consensus_min_points=6,metric_consensus_min_fraction=.5,metric_consensus_rotation_floor_deg=.5,metric_consensus_metric_floor_m=.03,relative_depth_sigma_max=.2,confirmation_frames=3,confirmation_span_frames=4,temporal_pair_lag_frames=2,point_budget='target factor precision1/N per point; original Huber normalization retained'),source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (job/'entry.py',job/'temporal_depth_birth_only.py',H/'depth_policies.py')})
        (job/'setup.json').write_text(json.dumps(setup,indent=2));proof[case+'/'+policy]=setup
(H/'prepared.json').write_text(json.dumps(proof,indent=2));print('Prepared',len(proof),'isolated cases; no GPU executed')
