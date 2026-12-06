"""Generate private frozen entries and pervariant setups before any GPU job."""
import hashlib,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205';O=D/'runtime';H=Path(json.loads((D/'paths.json').read_text())['remote_H'])
p=json.loads((R/'results/depth-scale-trials-20261203/plan.json').read_text());p['work']=str(H)
grant=json.loads((D/'grant.json').read_text());p['authorization']=grant['authorization'];p['limits']=grant['operator_limits']
(O/'plan.json').write_text(json.dumps(p,indent=2));shutil.copyfile(D/'grant.json',O/'grant.json')
for name in ('depth_policies.py','child_guard.py'):
 shutil.copyfile(R/'tools/depth_research_5h'/name,O/name)
for name in ('geometry_provider.py','factorial.py','test_contracts.py'):
 shutil.copyfile(Path(__file__).with_name(name),O/name)
completion=(R/'tools/depth_research_5h/birth_completion.py').read_text();needle='  self.log.write(json.dumps('
assert completion.count(needle)==1;completion=completion.replace(needle,'  self.research_fill=fill.copy();self.research_stamp=int(stamp)\n'+needle)
(O/'birth_completion.py').write_text(completion)
old=R/'results/depth-research-5h-20261204/gpu/jobs'
proof={}
variants=[('m3ed',v,0) for v in ('native','range_only','geometry_first')]+[('terrasentia',f'{v}_s{seed}',seed) for seed in (0,1) for v in ('native','mono_init','mono_prior','mono_both')]
for case,variant,seed in variants:
 family=variant.split('_s')[0];source=old/case/('mono_raw' if family.startswith('mono_') else 'all');job=O/'jobs'/case/variant
 assert not job.exists();job.mkdir(parents=True)
 for name in ('case.json','temporal_depth_birth_only.py'):shutil.copyfile(source/name,job/name)
 entry=(source/'entry.py').read_text();entry=entry.replace('manual_seed(a.initial_depth_seed + n)',f'manual_seed({seed} + n)')
 needle='        install_queries(slam, a, LV, torch, frontend_identity)\n';assert entry.count(needle)==1
 entry=entry.replace(needle,needle+f"        slam.frontend_stats['BA_initial_depth_seed'] = {seed}\n")
 if case=='m3ed':
  shutil.copyfile(Path(__file__).with_name('geometry_provider.py'),job/'geometry_provider.py')
  needle='        from online_depth import OnlineDepthSequence as RGBDSequence';assert entry.count(needle)==1
  entry=entry.replace(needle,'        from geometry_provider import GeometryOrderSequence as RGBDSequence')
  needle="        a.rgbd_identity.pop('depth_geometry', None)  # visual cache identity only";assert entry.count(needle)==1
  entry=entry.replace(needle,needle+"\n        a.rgbd_identity.pop('geometry_order', None)  # raw 2D cache identity; actualprovider.identity stays in run_stats")
 if family.startswith('mono_'):
  shutil.copyfile(Path(__file__).with_name('factorial.py'),job/'factorial.py')
  needle='    birth_completer=BirthCompletion(rgbd.intrinsics,a.z_max,a.out,\'mono_raw\')';assert entry.count(needle)==1
  entry=entry.replace(needle,needle+f"\n    from factorial import BirthFactorial\n    birth_factorial=BirthFactorial(a.out,{family!r})")
  needle='            slam.patches_[n, ok, 2] = invd[ok].view(-1, 1, 1)';assert entry.count(needle)==1
  entry=entry.replace(needle,'            factorial_initial=slam.patches_[n,:,2].clone()\n'+needle)
  needle='            slam.dprior_w_[n * M:(n + 1) * M] = prior_ok.float() * prior_weight';assert entry.count(needle)==1
  entry=entry.replace(needle,needle+'''
            assert birth_completer.research_stamp==int(rows[state['research_input_frame']][0])
            nn_mask=torch.as_tensor(birth_completer.research_fill[ys.detach().cpu().numpy(),xs.detach().cpu().numpy()],device=ok.device)&ok
            birth_factorial.apply(state['research_input_frame'],slam.patches_[n,:,2],slam.dprior_[n*M:(n+1)*M],slam.dprior_w_[n*M:(n+1)*M],factorial_initial,nn_mask)''')
  needle='        L, invd, prior_gate = load(k)';assert entry.count(needle)==1
  entry=entry.replace(needle,"        state['research_input_frame']=k\n"+needle)
  needle='    print(f"done: {n_ok} frames,';assert entry.count(needle)==1
  entry=entry.replace(needle,'    birth_factorial.close()\n'+needle)
 compile(entry,str(job/'entry.py'),'exec');(job/'entry.py').write_text(entry)
 setup=json.loads((source/'setup.json').read_text());cmd=setup['command'];cmd[2]=str(H/'blocking_entry.py');cmd[5]=str(H/'jobs'/case/variant/'entry.py');cmd[cmd.index('--out')+1]=str(H/'jobs'/case/variant/'full')
 cmd[cmd.index('--seed')+1]='0';cmd[cmd.index('--initial-depth-seed')+1]='0'
 setup.update(case=case,variant=variant,family=family,initialization_seed=seed,global_seed=0,cache_initialization_seed=0,geometry_order=family if case=='m3ed' else 'native_ZED',factorial_I=family in ('mono_init','mono_both'),factorial_P=family in ('mono_prior','mono_both'),scope='Same frozen SPCT3observations; causalgyroheading,accelOFF; noGTfedmethod',identity_separation='Original manifest/noise/camera/global+cacheinitializer identity remains strict. Actual depth geometry_order is separately declared in setup and reader.identity/run_stats; only actual2Dcache identity omits this processing choice.',timing='Instrumented freshNN+cachedBA+gyro whereNNused; otherwisecachedBA+gyro. Perframefactorialaudit common acrossNNfamilies; SPCT3inferenceexcluded.')
 setup['source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in job.iterdir() if f.suffix=='.py'}
 (job/'setup.json').write_text(json.dumps(setup,indent=2));proof[case+'/'+variant]=setup
(D/'prepared.json').write_text(json.dumps(proof,indent=2));(O/'prepared.json').write_text(json.dumps(proof,indent=2))
# Keep the tested evaluator/resource recorder; adapt only job names, provenance,
# authorization limits and additional source/result artifacts.
job=(R/'results/depth-research-2h-20261205/runtime/job.py').read_text()
job=job.replace('depth-research2h/','depth-mechanism/').replace("'depth-research-2h'","'depth-mechanism-ablation'").replace('renewed2h deadline','operator2h deadline')
job=job.replace('reuse_last_task_id=False,auto_connect_frameworks=False','task_type=Task.TaskTypes.testing,reuse_last_task_id=False,auto_connect_frameworks=False')
needle="    (out/'result.json').write_text(json.dumps(result,indent=2))";assert job.count(needle)==1
job=job.replace(needle,"    result['geometry_order']=setup['geometry_order']\n    if (out/'factorial-summary.json').exists():result['factorial']=json.loads((out/'factorial-summary.json').read_text())\n"+needle)
needle="    bundle=job/(mode+'-clearml-bundle.tar.gz')";assert job.count(needle)==1
job=job.replace(needle,"    sources += [f for f in (job/'geometry_provider.py',job/'factorial.py',H/'CPU-contracts.txt') if f.exists()]\n"+needle)
compile(job,'job.py','exec');(O/'job.py').write_text(job)
(O/'resource-admission.json').write_text(json.dumps(dict(allow_foreign=True,min_free_MiB=3072)))
frozen=R/'results/depth-research-5h-20261204/gpu/jobs/terrasentia/mono_raw/setup.json';shutil.copyfile(frozen,O/'frozen_terra_neural_setup.json')
(D/'source-SHA256.json').write_text(json.dumps({str(f.relative_to(O)):hashlib.sha256(f.read_bytes()).hexdigest() for f in O.rglob('*') if f.is_file()},indent=2))
print('Prepared11isolated variants and frozen recorder; noGPUrun')
