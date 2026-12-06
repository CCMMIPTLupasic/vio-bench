"""Prepare private cached-depth ablations. Does not execute a GPU operation."""
import hashlib,json,re,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
HOME=Path.home();base=HOME/'vb/lk-tracker-suite-20261130/ct3'
p=json.loads((base/'plan.json').read_text())
m3=HOME/'vb/native-lk-e0b9-20261129/drop-missing-birth'
mp=json.loads((m3/'plan.json').read_text())
p['cases']+=[c for c in mp['cases'] if c['key']=='m3ed']
(H/'plan.json').write_text(json.dumps(p,indent=2))
for f in base.glob('*.py'):
    if not (H/f.name).exists():shutil.copyfile(f,H/f.name)
shutil.copyfile(base/'common-gt.txt',H/'common-gt.txt')
gate="""        with_birth = cpu(birth_weights) > 0 if birth_weights is not None else False
        eligible = accepted & with_birth
        skipped = int(accepted.sum() - eligible.sum())
        self.summary['missing_birth_rows_dropped'] = self.summary.get('missing_birth_rows_dropped', 0) + skipped
        accepted = eligible"""
proof={}
for case in p['cases']:
    key=case['key'];source=m3 if key=='m3ed' else base
    entry=(source/f'{key}-entry.py').read_text()
    module=(source/'temporal_depth_birth_only.py').read_text()
    assert gate in module,'Unknown acceptance gate'
    old="""    if a.tracker != 'cotracker3':
        raise ValueError('Encoder options require CoTracker3')
    from vram_runtime import configure_encoder
    configure_encoder(network_core, 2, False)"""
    assert old in entry
    entry=entry.replace(old,'    # Cached ablation: encoder does not execute.')
    # Geometry changes depth factors, not immutable image queries/tracks. Keep
    # all visual identity checks and explicitly declare this one metadata diff.
    old='        a.rgbd_identity = dict(rgbd.identity, image_channels=a.image_channels)'
    assert old in entry
    entry=entry.replace(old,old+"\n        a.rgbd_identity.pop('depth_geometry', None)  # visual cache identity only")
    entry,n=re.subn(r"open\('[^'\n]+/"+key+r"-observer\.json'\)","open(Path(__file__).with_name('case.json'))",entry)
    if n==0 and key=='m3ed':
        old="Path(__file__).with_name('m3ed-observer.json')"
        assert entry.count(old)==1
        entry=entry.replace(old,"Path(__file__).with_name('case.json')");n=1
    assert n==1,(key,n)
    for mode in ('drop','all','late'):
        out=H/'jobs'/key/mode;out.mkdir(parents=True,exist_ok=True)
        assert not (out/'full').exists(),'Preserve earlier attempt'
        (out/'case.json').write_text(json.dumps(case,indent=2))
        (out/'entry.py').write_text(entry)
        patched=module
        if mode=='all':patched=module.replace(gate,'        # All available target depth, unchanged base acceptance.')
        if mode=='late':patched=module.replace(gate,"        from late_depth import apply_gate\n        accepted = apply_gate(self,poses,patches,intrinsics,ii,jj,kk,accepted,birth_weights,measurement,precision,pred)")
        (out/'temporal_depth_birth_only.py').write_text(patched)
        for f in (out/'entry.py',out/'temporal_depth_birth_only.py'):compile(f.read_text(),str(f),'exec')
        cmd=json.loads((source/(key+'-full')/'command.json').read_text())
        cmd=[str(HOME/'mamba/envs/leap/bin/python'),'-u',str(H/'blocking_entry.py'),'0',str(source/'leapvo-controlled.py'),str(out/'entry.py')]+cmd[6:]
        for flag,value in (('--tracker','cached'),('--select','cached')):cmd[cmd.index(flag)+1]=value
        for flag in ('--cotracker','--cotracker-weights','--superpoint','--superpoint-weights'):
            if flag in cmd:j=cmd.index(flag);del cmd[j:j+2]
        raw=Path(case['raw_cache']);cmd+=['--points-in',str(raw/'query_points'),'--cache-in',str(raw/'track_cache'),'--cache-noise-ablation']
        for sub in ('query_points','track_cache'):
            assert (raw/sub/'manifest.json').exists(),raw/sub
        setup=dict(case=key,variant=mode,command=cmd,sensors='saved SP/CT3 queries/tracks; corrected prepared depth; live past-only gyro-heading; accelerometerOFF',timing='cached BA/emit only; excludes SP/CT3 inference',allowed_cache_identity_change='rgbd.depth_geometry excluded from visual-only identity; actual depth correction retained; existing linear->disparity whitelist retained',source_sha256={str(source/f):hashlib.sha256((source/f).read_bytes()).hexdigest() for f in (f'{key}-entry.py','temporal_depth_birth_only.py')},generated_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (out/'entry.py',out/'temporal_depth_birth_only.py')})
        (out/'setup.json').write_text(json.dumps(setup,indent=2));proof[key+'/'+mode]=setup
(H/'prepared.json').write_text(json.dumps(proof,indent=2));print('Prepared15 isolated cached BA jobs; no GPU executed')
