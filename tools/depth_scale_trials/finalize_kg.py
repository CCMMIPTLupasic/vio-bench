"""Stage reviewable KG patches, or apply after kg-sync with --apply."""
import json,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-scale-trials-20261203';A=D/'diagnosis-20261204'

def nodes():
    x=json.loads((A/'diagnosis.json').read_text());t=x['terrasentia'];m=x['m3ed']
    base=dict(review='draft',author='codex',date='2026-12-04')
    def evidence(case):return [dict(id=f'exp/{case}-depth-{v}-full-20261203',rel='supports') for v in ('all','drop','late')]
    result={
      'exp/depth-gate-posthoc-audit-20261204':dict(base,status='done',config=dict(where='User Mac CPU; no GPU',method='Read-only paired trajectory audit, Sim3 diagnostic, six fixed time bins and a synthetic gate counterexample',data='15 completed cached all/drop/late runs; sameGT intersections; saved drive videos',registration='Backfilled posthoc analysis; setup.json written before computations. Existing odometry runs were preregistered.',eval='One globalSE3scale1 primary; GT-fitted Sim3 diagnostics only; nominal3s disjoint chords, GT>.5m',sensors='No new sensor inputs; saved SPCT3,prepared depth,gyro-heading; accelerometerOFF',code='tools/depth_scale_trials/{diagnose,render_diagnosis}.py',repeats=1),raw=[dict(kind='setup',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/setup.json'),dict(kind='diagnosis',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/diagnosis.json'),dict(kind='toy',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/gate-trap-check.json')]),
      'finding/terrasentia-cached-drop-birth-causal-regression-20261204':dict(base,status='tentative',claim=f'Same cached CT3 observations,n1,1773sameGPS: disabling drop-missing-birth restores heading APE {t["drop"]["SE3_APE_m"]:.6f}->{t["all"]["SE3_APE_m"]:.6f}m; conservative late gate reaches only {t["late"]["SE3_APE_m"]:.6f}m.',evidence=evidence('terrasentia'),supersedes='finding/terrasentia-drop-depth-regression-candidate-20261203',raw=[dict(kind='paired',uri='proj://results/depth-scale-trials-20261203/gpu-paired.json')]),
      'finding/depth-gates-mixed-five-dataset-transfer-20261204':dict(base,status='tentative',claim='Same cachedSPCT3,gyro-heading,accelOFF,n1: no universally best all/drop/late gate. Terra all wins greatly; M3ED late only2.7% belowdrop,Park late~drop,Garden drop best,Rosario nearly identical.',evidence=sum([evidence(c) for c in x],[]),raw=[dict(kind='paired',uri='proj://results/depth-scale-trials-20261203/gpu-paired.json')]),
      'finding/m3ed-late-depth-scale-not-shape-20261204':dict(base,status='tentative',claim=f'CachedCT3 M3ED,n1: late SE3 {m["late"]["SE3_APE_m"]:.3f}m vsdrop {m["drop"]["SE3_APE_m"]:.3f}m; diagnosticSim3 {m["late"]["diagnostic_Sim3_APE_m"]:.3f} vs {m["drop"]["diagnostic_Sim3_APE_m"]:.3f}m. GT-fitted scale explains {100*m["late"]["MSE_fraction_removed_by_global_scale"]:.2f}% late MSE; no shape gain shown.',evidence=evidence('m3ed')+[dict(id='exp/depth-gate-posthoc-audit-20261204',rel='supports')],raw=[dict(kind='diagnosis',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/diagnosis.json')]),
      'finding/late-depth-self-gate-rejects-perfect-depth-toy-20261204':dict(base,status='tentative',claim='Synthetic structural counterexample: current late gate rejects3perfect5m observations if map depth is10m, but accepts them when map depth is5m. This proves possible self-locking, not the cause of the real Terra failure.',evidence=[dict(id='exp/depth-gate-posthoc-audit-20261204',rel='supports')],raw=[dict(kind='toy',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/gate-trap-check.json')]),
      'hyp/late-depth-self-consistency-locks-terra-scale':dict(base,status='open',claim='Terra late-depth remains poor because current-map residual/source-depth gates block independent metric corrections during within-row scale contraction. Remove these self-gates only in a paired control; retain independent stereo reliability.',based_on=['finding/terrasentia-cached-drop-birth-causal-regression-20261204','finding/late-depth-self-gate-rejects-perfect-depth-toy-20261204'],raw=[dict(kind='exploratory_time_pattern',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/reset-pattern.json')]),
    }
    scale=D/'ct3-scale-summary.json'
    if scale.exists():
        rows=json.loads(scale.read_text())
        claim='New cachedCT3 M3ED,n1,1191sameGT: fixed causal stereo windows give '+','.join(f'{r["variant"]} {r["baseline_APE_m"]:.3f}->{r["corrected_APE_m"]:.3f}m' for r in rows)+';13future-only updates;prefix tests pass. Not end-to-end live.'
        result['finding/m3ed-ct3-causal-stereo-scale-20261204']=dict(base,status='tentative',claim=claim,evidence=[dict(id=f'exp/m3ed-ct3-stereo-scale-{r["variant"]}-20261204',rel='supports') for r in rows],raw=[dict(kind='result',uri='proj://results/depth-scale-trials-20261203/ct3-scale-summary.json'),dict(kind='donor',uri='proj://results/upstream-review-20261203/source.json'),dict(kind='independent_validation',uri='proj://results/depth-scale-trials-20261203/ct3-scale-independent-check.json')])
    return result

def main(apply=False):
    dest=ROOT/'kg/nodes' if apply else A/'kg-patch/nodes'
    for key,node in nodes().items():
        p=dest/(key+'.md');p.parent.mkdir(parents=True,exist_ok=True)
        data='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nDraft; source metrics are script-derived. GT used only for evaluation. No new GPU launch.\n'
        assert len(data.encode())<=3000,(key,len(data.encode()))
        p.write_text(data)
    if apply:
        from trial_results import record
        record()
        x=json.loads((A/'diagnosis.json').read_text())
        for case,variants in x.items():
            for mode,r in variants.items():
                p=dest/'exp'/f'{case}-depth-{mode}-full-20261203.md'
                _,header,body=p.read_text().split('---',2);s=yaml.safe_load(header)
                s['metrics'].update(diagnostic_Sim3_APE_m=r['diagnostic_Sim3_APE_m'],GT_fitted_scale=r['GT_fitted_global_scale'])
                ref=dict(kind='posthoc_diagnosis',uri='proj://results/depth-scale-trials-20261203/diagnosis-20261204/diagnosis.json')
                if ref not in s['raw']:s['raw'].append(ref)
                assert len(s['metrics'])<=12
                p.write_text('---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body)
        summary=D/'ct3-scale-summary.json'
        if summary.exists():
            for r in json.loads(summary.read_text()):
                p=dest/'exp'/f'm3ed-ct3-stereo-scale-{r["variant"]}-20261204.md'
                _,header,body=p.read_text().split('---',2);s=yaml.safe_load(header)
                s.update(status='done',metrics={k:r[k] for k in ('baseline_APE_m','corrected_APE_m','GT','updates','gain_min','gain_max','filter_CPU_wall_s')})
                ref=dict(kind='result',uri='proj://results/depth-scale-trials-20261203/ct3-scale/'+r['variant']+'/result.json')
                if ref not in s['raw']:s['raw'].append(ref)
                p.write_text('---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body)
    print('Applied' if apply else 'Staged',len(nodes()),'draft nodes')

if __name__=='__main__':main('--apply' in sys.argv)
