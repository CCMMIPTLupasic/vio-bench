"""Freeze source-only ablations around the reproduced SPCT3/heading control."""
import hashlib,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205';O=D/'runtime';H=Path(json.loads((D/'paths.json').read_text())['remote_H'])
p=json.loads((R/'results/depth-scale-trials-20261203/plan.json').read_text());p['work']=str(H);grant=json.loads((D/'grant.json').read_text());p['authorization']=grant['authorization'];p['limits']=grant['operator_limits']
(O/'plan.json').write_text(json.dumps(p,indent=2));shutil.copyfile(D/'grant.json',O/'grant.json')
for name in ('depth_policies.py','child_guard.py'):shutil.copyfile(R/'tools/depth_research_5h'/name,O/name)
proof={};source=R/'results/depth-mechanism-ablation-20261205/gpu/jobs/m3ed/native'
for variant in ('native','common_sgbm','common_sparse','sparse_fill'):
 job=O/'jobs/m3ed'/variant;assert not job.exists();job.mkdir(parents=True)
 for name in ('case.json','temporal_depth_birth_only.py','geometry_provider.py'):shutil.copyfile(source/name,job/name)
 for name in ('adapter.py','sparse_stereo.py','stereo_matcher.py'):shutil.copyfile(Path(__file__).with_name(name),job/name)
 entry=(source/'entry.py').read_text()
 needle='    def load(k):';assert entry.count(needle)==1;entry=entry.replace(needle,'    from adapter import install as install_sparse_stereo\n    sparse_stereo=install_sparse_stereo(slam,rgbd,a,t)\n'+needle)
 needle='        L, invd, prior_gate = load(k)';assert entry.count(needle)==1;entry=entry.replace(needle,needle+'\n        sparse_stereo.advance(k,L)\n        invd,prior_gate=sparse_stereo.birth(k,invd,prior_gate)')
 needle='    online.close()';assert entry.count(needle)==1;entry=entry.replace(needle,needle+'\n    sparse_stereo.close()')
 compile(entry,str(job/'entry.py'),'exec');(job/'entry.py').write_text(entry)
 setup=json.loads((source/'setup.json').read_text());cmd=setup['command'];cmd[2]=str(H/'blocking_entry.py');cmd[5]=str(H/'jobs/m3ed'/variant/'entry.py');cmd[cmd.index('--out')+1]=str(H/'jobs/m3ed'/variant/'full')
 setup.update(variant=variant,family=variant,geometry_order='native',factorial_I=False,factorial_P=False,timing='CachedBA+gyroheading, live sparse stereo matching/image I/O/audit included. SPCT3inferenceexcluded. Native reads sameL/R foridentity but performsnomatching.',depth_sampler=variant,source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in job.iterdir() if f.suffix=='.py'},sampler_contract='common_sgbm/common_sparse share original-valid AND rawstereo-valid at requested pixels, and nativeprecision; source values only differ. sparse_fill adds rawvalid missingnative. Native reader hash checks unchanged; sampler is a separate declared observation layer.',sigma_disp_px=.5,disparity_bias_px=1.5,reverse_cycle_max_px=1.)
 (job/'setup.json').write_text(json.dumps(setup,indent=2));proof[variant]=setup
(D/'prepared.json').write_text(json.dumps(proof,indent=2));(O/'prepared.json').write_text(json.dumps(proof,indent=2))
job=(R/'results/depth-mechanism-ablation-20261205/runtime/job.py').read_text().replace('depth-mechanism/','m3ed-sparse-stereo/').replace("'depth-mechanism-ablation'","'m3ed-sparse-stereo'")
needle="    (out/'result.json').write_text(json.dumps(result,indent=2))";assert job.count(needle)==1
job=job.replace(needle,"    result['sparse_stereo']=json.loads((out/'sparse-stereo-summary.json').read_text())\n"+needle)
needle="    bundle=job/(mode+'-clearml-bundle.tar.gz')";assert job.count(needle)==1
job=job.replace(needle,"    sources += [job/n for n in ('adapter.py','sparse_stereo.py','stereo_matcher.py')]\n"+needle)
compile(job,'job.py','exec');(O/'job.py').write_text(job)
(O/'resource-admission.json').write_text(json.dumps(dict(allow_foreign=True,min_free_MiB=3072)))
(D/'source-SHA256.json').write_text(json.dumps({str(f.relative_to(O)):hashlib.sha256(f.read_bytes()).hexdigest() for f in O.rglob('*') if f.is_file()},indent=2))
print('Prepared4frozen GPUvariants; no GPUlaunch')
