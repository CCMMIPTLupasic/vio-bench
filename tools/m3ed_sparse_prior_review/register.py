"""Record proposed architecture and hypothesis, without creating an execution queue."""
from pathlib import Path
import yaml
R=Path(__file__).resolve().parents[2]
common=dict(review='draft',author='codex',date='2026-12-05')
raw=[dict(kind='review',uri='proj://results/baseline-suite-20261127/report.html'),dict(kind='evidence',uri='proj://results/m3ed-sparse-prior-review-20261205/evidence.json')]
nodes={
 'paper/stereo-dso-2017':(dict(title='Stereo DSO: Large-Scale Direct Sparse Visual Odometry with Stereo Cameras',raw=[dict(kind='paper',uri='https://arxiv.org/abs/1708.07878')]),'Wang, Schwoerer, Cremers, ICCV2017. Static-stereo and temporal observations share an active-window optimization. Architectural precedent, not validation of this project on M3ED.'),
 'paper/inverse-depth-parametrization-2008':(dict(title='Inverse Depth Parametrization for Monocular SLAM',raw=[dict(kind='paper',uri='https://web.mit.edu/2.166/www/handouts/davison_tro2008.pdf')]),'Civera, Davison, Montiel, TRO2008. Inverse-depth uncertainty and low-parallax features; monocular geometry alone retains scale ambiguity.'),
 'arch/m3ed-persistent-sparse-stereo-priors-20261205':(dict(summary='Proposed bounded sparse landmark bank: stable physical IDs, raw right-camera observations, source inverse-depth uncertainty, joint pose/depth factors. Fixed-query source ablation first; no new run or execution grant.',uses=['method/sp-ct3-tracked-rgbd'],related=['arch/sp-ct3-depth-boundary','finding/m3ed-live-sparse-stereo-scale-20261204','finding/m3ed-missing-depth-late-availability-limited-20261205','finding/leapvo-stereo-prior-simple-gates-no-win'],cites=['paper/stereo-dso-2017','paper/inverse-depth-parametrization-2008'],raw=raw),'''First compare SGBM vs sparse stereo on identical point/frame support using the same inverse-depth factor; new matched control required.
Then separate recovered missing-depth coverage, right-reprojection factor representation, stable IDs/lifetime and native-rate LK.
Existing successful scale helper re-detects corners pairwise; it does not test persistent physical landmarks.
Joint measurement rows enter before Schur; replace same-observation SGBM factors rather than adding an independent duplicate.
Original raw stereo matcher lacks right-to-left cycle and uses same-row search; source calibration and gyro bias remain potential shared errors.
No self-triangulation posterior recycled as independent prior. A marginalized prior must replace used measurements and preserve dependencies.
No-depth points can remain bearing observations; far points can help rotation but offer weak translation information.
Bound active memory; anchor removal requires proper reanchoring/covariance handling. Published old poses remain immutable.
User requested study, favors geometric tracking over neural depth. This architecture is proposed, not implemented or queued.'''),
 'hyp/m3ed-sparse-right-observations-improve-metric-support-20261205':(dict(status='open',claim='Replacing SGBM depth with checked sparse stereo measurements at fixed SP/CT3 point/frame support can improve M3ED metric accuracy; persistent physical tracks may add further benefit. Test source, coverage, factor representation and tracking separately.',based_on=['finding/m3ed-live-sparse-stereo-scale-20261204','finding/m3ed-depth-gate-order-controlled-result-20261205','finding/m3ed-learned-depth-not-better-reference-20261205','finding/m3ed-lk-tracker-lower-scale-error-and-resources-20261130'],related=['arch/m3ed-persistent-sparse-stereo-priors-20261205'],raw=raw),'''Study only: no experiment execution requested by this node. Accelerometer remains off.
Success requires sameGT one-global-SE3 scale1, complete input/pose coverage and source-independent depth diagnostics, not only smaller self residuals.
Log full runtime/recording ratio, latency, RAM and GPU allocated/reserved/own/device; cached tracking timing separately.
Fixed-query same-support source comparison comes before new tracker/landmark lifetime. GT never enters matching or method priors.''')}
prepared=[]
for name,(fields,body) in nodes.items():
 path=R/'kg/nodes'/f'{name}.md';text='---\n'+yaml.safe_dump(dict(common,**fields),sort_keys=False,allow_unicode=True)+'---\n'+body+'\n'
 assert len(text.encode())<=3000,(name,len(text.encode()))
 assert not path.exists(),f'Preserve existing node: {name}'
 prepared.append((path,text))
for path,text in prepared:
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
print('Recorded proposed architecture, hypothesis and paper sources; no queued runs')
