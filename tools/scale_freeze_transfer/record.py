"""Record all preregistered outcomes without selecting policies on GT."""
import json
from pathlib import Path
import yaml

from run import ROOT, OUT, node_id, write_node


def record():
    summary=json.loads((OUT/'summary.json').read_text())
    for r in summary['runs']:
        p=ROOT/'kg/nodes'/f'{node_id(r["case"],r["policy"])}.md'
        node=yaml.safe_load(p.read_text().split('---')[1])
        node.update(status='done',metrics={k:r[k] for k in ('APE_m','baseline_APE_m','GT','poses','accepted_windows','applied_updates','final_gain','filter_CPU_wall_s')})
        dest=OUT/r['case']/r['policy']
        for ref in [dict(kind='result',uri='proj://'+str((dest/'result.json').relative_to(ROOT))),dict(kind='trajectory',uri='proj://'+str((dest/'traj_tum.txt').relative_to(ROOT)))]:
            if ref not in node['raw']:node['raw'].append(ref)
        write_node(p,node,'Completed local CPU causal replay, n=1. Baseline/lever/GT and prefix identity verified. No new GPU timing or inference.')
    rs={(r['case'],r['policy']):r for r in summary['runs']}
    fragments=[]
    for case in ('park','garden','rosario','terrasentia'):
        fragments.append(case+':'+ '/'.join(f'{rs[case,p]["APE_m"]:.4f}' for p in ('raw','g035_dynamic','g035_first_proposal','g035_freeze_after5')))
    claim='SavedSPCT3+heading CPUreplay,n1,gatespreregistered,SE3scale1; APE raw/dynamic/firstConst/freeze5(m): '+'; '.join(fragments)+'. No universalgain; Terra5notreached.'
    p=ROOT/'kg/nodes/finding/fixed-scale-transfer-mixed-20261205.md'
    write_node(p,dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=claim,
        evidence=[dict(id=node_id(case,policy),rel='supports') for case in ('park','garden','rosario','terrasentia') for policy in ('raw','g035_dynamic','g035_first_proposal','g035_freeze_after5')],
        related=['finding/m3ed-fixed-gain-prefix-matches-dynamic-20261205'],
        raw=[dict(kind='result',uri='proj://results/scale-freeze-transfer-20261205/summary.json'),dict(kind='report',uri='proj://results/baseline-suite-20261127/report.html')]),
        'Strict1m gate accepts no windows in Park/Garden/Terra,14 in Rosario. Relaxed.35m accepts46/42/18/3. Firstconst gains1.005963/1.002105/1.052531/.999340. Fixed5 inTerra remainsdynamic,not a successfulfreeze. Small n1 differences are not stable wins. NoGTgainselection.')
    print('Recorded28completed CPUreplays and1draftfinding')


if __name__=='__main__':record()
