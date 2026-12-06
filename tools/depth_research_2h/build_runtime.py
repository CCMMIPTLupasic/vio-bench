"""Versioned runtime adapter: only authorization/deadline/logging paths change."""
import hashlib,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205';out=D/'runtime';out.mkdir(exist_ok=True)
old=R/'tools/depth_research_5h'
for name in ('depth_policies.py','child_guard.py','birth_completion.py'):
 shutil.copyfile(old/name,out/name)
shutil.copyfile(old/'prepare.py',out/'prepare_base.py')
source=R/'results/depth-research-5h-20261204/gpu/jobs/terrasentia/mono_raw'
shutil.copyfile(source/'entry.py',out/'frozen_terra_neural_entry.py');shutil.copyfile(source/'setup.json',out/'frozen_terra_neural_setup.json')
shutil.copyfile(R/'tools/depth_research_2h/prepare_stage.py',out/'prepare_stage.py')
job=(old/'job.py').read_text()
job=job.replace("key,variant,mode=sys.argv[1:4];full=mode=='full';job=H/'jobs'/key/variant", "key,variant,mode=sys.argv[1:4];full=mode=='full';job=H/'jobs'/key/variant\ngrant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-grant['GPU_reserve_s']")
job=job.replace('depth-research5h/','depth-research2h/').replace('/20261204\'','/20261205\'')
job=job.replace("['depth-research-5h','cached-no-NN','as-emitted','accel-OFF','review-draft']","['depth-research-2h','cached-SPCT3','fresh-NN-depth' if variant.startswith('mono_') else 'recorded-depth','as-emitted','accel-OFF','review-draft']")
job=job.replace("limits='2700s/job; absolute5h research deadline in grant.json; serial existingGPU,no paidresources'","limits='2700s/job; renewed2h deadline in grant.json; reserve600s; serialourGPU,no paidresources'")
job=job.replace("authorization='04Dec user allocates5hours to investigate proposed depth/scale approaches'","authorization=grant['authorization']")
job=job.replace("until=json.loads((H/'grant.json').read_text())['deadline_unix']-900","until=deadline")
job=job.replace("json.loads((H/'grant.json').read_text())['deadline_unix']-time.time()-900","deadline-time.time()")
assert "-900" not in job
job=job.replace('import fcntl,json,os,resource,signal,subprocess,sys,threading,time,traceback','import fcntl,json,os,resource,signal,subprocess,sys,tarfile,threading,time,traceback')
job=job.replace('auto_resource_monitoring=False)','auto_resource_monitoring=False,auto_connect_streams=False)')
start=job.index("    for name in ('wall_total_s','duration_s','ratio','processed_frames'):")
end=job.index('\nexcept BaseException:',start)
job=job[:start]+"    # Scalar API is quota-blocked; exact scalars stay in per-job result.json artifact.\n"+job[end:]
start=job.index('    for f in out.rglob(\'*\'):\n')
end=job.index("    sources=[job/'entry.py'",start)
job=job[:start]+job[end:]
needle="    for f in sources:task.upload_artifact('source-'+f.name,artifact_object=str(f),wait_on_upload=True)"
assert job.count(needle)==1
replacement="""    bundle=job/(mode+'-clearml-bundle.tar.gz')
    assert not bundle.exists(),'Preserve unexpected prior bundle'
    with tarfile.open(bundle,'w:gz') as tar:
        for f in out.rglob('*'):
            if f.is_file() and not f.is_symlink():tar.add(f,arcname=str(f.relative_to(out)),recursive=False)
        for f in sources:tar.add(f,arcname='source/'+f.name,recursive=False)
    task.upload_artifact('run-bundle',artifact_object=str(bundle),wait_on_upload=True)
    if (out/'result.json').exists():task.upload_artifact('metrics',artifact_object=str(out/'result.json'),wait_on_upload=True)
    task.upload_artifact('setup',artifact_object=str(job/'setup.json'),wait_on_upload=True)
    bundle.unlink()  # only this disposable upload archive; original run files retained"""
job=job.replace(needle,replacement)
compile(job,'job.py','exec');(out/'job.py').write_text(job)
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
(D/'runtime-SHA256.json').write_text(json.dumps(manifest,indent=2));print('Runtime staged; frozen numerical policies unchanged')
