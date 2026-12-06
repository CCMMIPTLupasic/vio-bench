"""Register fixed research comparisons before GPU execution."""
import json,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
proof=json.loads((D/'prepared.json').read_text());grant=json.loads((D/'plan.json').read_text())
policies=('all','drop','late','no_residual','no_source','no_self','metric_consensus','point_budget','birth_only')
jobs=[(case,policy) for case in ('m3ed','terrasentia') for policy in policies]
jobs += [(case,policy) for case in ('rosario','park','garden') for policy in ('metric_consensus','point_budget','birth_only')]
base=dict(review='draft',author='codex',date='2026-12-04')
node=dict(base,status='open',claim='Repeated target-depth observations of one landmark are correlated; capping their combined information at one observation,or birth-only depth,may reduce M3ED scale bias without losing Terra metric observability.',based_on=['finding/depth-gates-mixed-five-dataset-transfer-20261204'],raw=[dict(kind='design',uri='proj://results/depth-research-5h-20261204/architecture.json')])
(R/'kg/nodes/hyp/temporal-depth-correlated-information-overweights-m3ed.md').write_text('---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nFixed1/N likelihood tempering, original Huber normalization and birth prior retained; no GT-driven threshold sweep.\n')
for case,policy in jobs:
    original=proof[case+'/'+policy]
    for mode in ('smoke','full'):
        cfg=dict(where='Existing sshgpu RTX5060Ti,torch2.8cu128;privateELF64 userspace580.178.04 matched loadedkernel; no globaldriver change',code='frozen previous CT3 entries; generatedSHA256 and policyparameters in prepared.json; tools/depth_research_5h',case=case,policy=policy,run_mode=mode,data=case+(' complete prepared nonScout sequence' if mode=='full' else ' first12s causal prefix'),cam='Same immutable SuperPoint/CoTracker3 queries/tracks; same prepared camera/depth bytes',depth='Original registered opticalZ; M3ED+1.5px/Rosario explicitrays preserved; othermaps native',imu='Live past-only gyro-heading; accelerometerOFF; no gyro feedback to BA',method=policy,policy_parameters=json.dumps(original['config'],separators=(',',':')),eval='OneSE3scale1; intersectionGT across variants; TerraGPSXY with assumedz0; n1; noGTininputs',limits='2700sjob; absolute deadline '+grant['deadline_UTC']+'; reserve15min; serial,no paidresources',runtime_scope='Cached BA/emit only; excludesSPCT3 inference; p50/p95,wall/record,RAM,allocated/reserved,device/ownNVML,foreignPIDs logged',storage='Active tmpfs; perjob ClearML+event-driven Mac backup; previous data/results untouched',authorization='04Dec user gives5hours to investigate proposed depth/scale approaches')
        assert len(cfg['policy_parameters'])<=400
        parent='exp/'+case+'-depth-'+(policy if policy in ('all','drop','late') else 'all')+'-full-20261203'
        tests=['hyp/temporal-depth-correlated-information-overweights-m3ed'] if policy in ('point_budget','birth_only') else ['hyp/late-depth-self-consistency-locks-terra-scale']
        node=dict(base,status='planned',config=cfg,parent=parent,tests=tests,raw=[dict(kind='setup',uri='proj://results/depth-research-5h-20261204/prepared.json'),dict(kind='grant',uri='proj://results/depth-research-5h-20261204/plan.json')])
        body='Setup beforeGPU. Birth-history records input-frame availability; depth-history records lastBA window perframe, not independent route counts. Current-window masks do not count repeated BA iterations as evidence.\n'
        text='---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\n'+body
        assert len(text.encode())<=3000,(case,policy,len(text.encode()))
        name=f'depth5h-{case}-{policy.replace("_","-")}-{mode}-20261204.md'
        path=R/'kg/nodes/exp'/name
        assert not path.exists(),path
        path.write_text(text)
print('Registered',len(jobs)*2,'smoke/full jobs; fixed modes, no posthoc selection')
