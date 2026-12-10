"""Plan by default. --execute is an explicit later operator action, with ClearML."""
import argparse,json,shlex,shutil
from pathlib import Path
from jobs import build_plan
from executor import execute_job,atomic_json
from collect import collect


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',required=True)
    ap.add_argument('--repo',default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument('--execute',action='store_true');ap.add_argument('--resume',action='store_true')
    ap.add_argument('--check-inputs',action='store_true')
    a=ap.parse_args();config=json.loads(Path(a.manifest).read_text());repo=Path(a.repo).resolve()
    plan=build_plan(config,repo)
    context={'repo':str(repo)};root=Path(str(config['output']).format_map(context))
    if not root.is_absolute():root=repo/root
    context['output']=str(root)
    produced=[Path(p) for job in plan for p in job['outputs']]
    missing=sorted({p for job in plan for p in job['inputs'] if not Path(p).exists()
                    and not any(Path(p)==out or out in Path(p).parents for out in produced)})
    missing+=sorted({j['argv'][0] for j in plan if not shutil.which(j['argv'][0])})
    atomic_json(root/'plan.json',dict(schema=1,execution_requested=a.execute,missing_inputs=missing,jobs=plan))
    (root/'commands.txt').write_text('\n'.join(shlex.join(j['argv']) for j in plan)+'\n')
    print(json.dumps(dict(jobs=len(plan),execution_requested=a.execute,missing_inputs=missing,output=str(root)),indent=2))
    if missing and (a.execute or a.check_inputs):raise ValueError('Missing static inputs; see plan.json')
    if (a.execute or a.check_inputs) and any(job['kind']=='raw' for job in plan):
        from assets import verify
        asset_root=Path(config.get('assets','{repo}/assets').format_map(context))
        if not asset_root.is_absolute():asset_root=repo/asset_root
        verify(asset_root)
    if not a.execute:return 0
    from tracking_log import ClearMLLog
    project=config.get('clearml_project')
    if not isinstance(project,str) or not project.strip():raise ValueError('clearml_project is required for execution')
    logger=ClearMLLog(project);states={}
    for job in plan:
        if any(states.get(parent)!='done' for parent in job['dependencies']):
            states[job['id']]='blocked'
            atomic_json(root/'job-state'/(job['id']+'.json'),dict(status='blocked',argv=job['argv'],error='Dependency did not complete'))
            continue
        try:result=execute_job(job,root,resume=a.resume,logger=logger)
        except BaseException:collect(plan,root);raise
        states[job['id']]=result['status']
        collect(plan,root)
        if result['status']!='done' and config.get('stop_on_failure',True):break
    result=collect(plan,root)
    return 0 if result['all_done'] else 1


if __name__=='__main__':raise SystemExit(main())
