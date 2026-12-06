"""Record checked local-length diagnostic outcomes, retaining draft review."""
import json,yaml
from length_oracle import ROOT,OUT,nodepath
def main():
 data=json.loads((OUT/'analysis.json').read_text());verify=json.loads((OUT/'verification.json').read_text());assert verify['status']=='passed'
 for row in data['results']:
  p=nodepath(row['source'],row['variant']);node=yaml.safe_load(p.read_text().split('---')[1]);node.update(status='done',metrics={k:row[k] for k in ('APE_m','Sim3_m','global_GT_scale','GT_used','GT_total','RMSE_reduction_percent','MSE_reduction_percent')})
  node['raw'].append(dict(kind='result',uri='proj://results/m3ed-length-oracle-20261206/analysis.json'))
  text='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nCompleted GT length oracle, not method output. Native span clipped to exact matched GT bounds before scoring: no extrapolation; original1191eval preserved. Independent scorer and exact corrected window-chord checks pass.\n';assert len(text.encode())<3000;p.write_text(text)
 rows={r['variant']:r for r in data['results'] if r['source']=='first_proposal'}
 b=rows['baseline'];w=rows['chord_3s']
 finding=dict(status='tentative',review='draft',date='2026-12-06',author='codex',claim=f"M3ED savedfirstproposal replay,n1,same1191GT oneSE3scale1: GTlength oracle3s reducesAPE{b['APE_m']:.6f}to{w['APE_m']:.6f}m,{w['MSE_reduction_percent']:.2f}%MSE. 1/9s agree~3.26m; nativeGTsteps3.410m. Direction/shape residual dominates this diagnostic,not strictbound.",evidence=[dict(id='exp/'+nodepath('first_proposal',v).stem,rel='supports') for v in rows],raw=[dict(kind='result',uri='proj://results/m3ed-length-oracle-20261206/analysis.json'),dict(kind='verification',uri='proj://results/m3ed-length-oracle-20261206/verification.json')])
 text='---\n'+yaml.safe_dump(finding,sort_keys=False,allow_unicode=True)+'---\nGTfuture onlydiagnostic; positive gains preserve allnative incrementdirections. NoGTendpointreset orperwindow alignment. Doesnot separate tracking/depthassociation/rotation causes; no new estimator/inference. RelativeMSE reduction depends on this correction;not an orthogonal causal decomposition.\n';assert len(text.encode())<3000
 (ROOT/'kg/nodes/finding/m3ed-local-length-oracle-leaves-direction-residual-20261206.md').write_text(text)
 print('Recorded15diagnostics+1draftfinding')
if __name__=='__main__':main()
