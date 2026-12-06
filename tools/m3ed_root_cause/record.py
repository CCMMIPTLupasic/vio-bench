"""Close registered diagnostics and retain bounded, draft conclusions in KG."""
import json,yaml
from pathlib import Path
from run import ROOT,OUT

def load(name):return json.loads((OUT/name).read_text())
def nid(v):return 'exp/m3ed-rootcause-'+v.replace('_','-').lower()+'-20261206'
def put(path,node,body):
    text='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\n'+body+'\n';assert len(text.encode())<=3000,(path,len(text.encode()));path.write_text(text)
def finish(v,metrics,result):
    path=ROOT/'kg/nodes'/f'{nid(v)}.md';s=yaml.safe_load(path.read_text().split('---')[1]);s.update(status='done',metrics=metrics)
    r=dict(kind='result',uri='proj://results/m3ed-root-cause-20261206/'+result)
    if r not in s['raw']:s['raw'].append(r)
    put(path,s,'Completed local CPU diagnostic. Not originalCUDA VO or trajectoryAPE. Source/masks/GT/proxy limitations retained in analysis.json.')
def finding(slug,claim,variants,body):
    node=dict(review='draft',date='2026-12-06',author='codex',status='tentative',claim=claim,evidence=[dict(id=nid(v),rel='supports') for v in variants],
        raw=[dict(kind='result',uri='proj://results/m3ed-root-cause-20261206/analysis.json'),dict(kind='report',uri='proj://results/baseline-suite-20261127/report.html')])
    put(ROOT/'kg/nodes/finding'/f'{slug}.md',node,body)

def record():
    a=load('analysis.json');initial=load('result.json');attribution=load('attribution.json');reference=load('independent-reference.json')
    finish('geometry',dict(windows=a['windows'],moving_windows=a['moving_windows']), 'paired-geometry.json')
    finish('image_tracks',dict(windows=a['windows'],moving_pairs=a['common_motion_pairs']), 'image-comparison.json')
    for r in initial['translation']:finish(r['variant'],dict(pairs=r['pairs'],moving_pairs=r['moving_pairs'],along_ratio_median=r['along_GT_ratio']['median'],direction_deg_median=r['direction_deg']['median'],failures=r['failures']),'result.json')
    for r in attribution['all_CT3']:finish(r['variant'],dict(moving_pairs=r['moving_pairs'],along_ratio_median=r['along_GT_ratio']['median'],same_pairs=r['same_pair_count'],same_pair_ratio_median=r['along_GT_ratio_on_original_pairs']['median']),'attribution.json')
    for r in attribution['scale_evidence']:finish('scale_evidence_'+r['depth'],dict(moving_pairs=r['moving_pairs'],scale_2D=r['scale_2D']['median'],scale_depth=r['scale_target_depth']['median'],depth_below_2D=r['depth_scale_below_2D']),'scale-evidence-pairs.json')
    for r in a['random_controls']:finish('random_equal_count' if r['strategy']=='uniform' else 'random_depth_spatial',dict(replicates=r['replicates'],mean_abs_scale_error=r['mean_absolute_scale_error'],image_selected_error=r['selected_mean_error'],fraction_as_good=r['fraction_replicates_error_le_selected']),'random-controls.json')
    finish('visual_depth_confidence_path',dict(nonzero_levels=3,zero_rejects=1),'code-confidence-audit.json')
    for r in a['gauge']:finish('gauge_'+r['tracker']+'_'+r['kind'],dict(windows=r['scale']['n'],scale_median=r['scale']['median'],scale_p10=r['scale']['p10'],scale_p90=r['scale']['p90']),'independent-reference.json')
    for r in a['proxy']:finish(r['variant'],dict(windows=r['windows'],metric_gain_median=r['metric_gain']['median'],metric_gain_p10=r['metric_gain']['p10'],metric_gain_p90=r['metric_gain']['p90'],cost_ratio_median=r['cost_ratio']['median']),'window-interventions.json' if any(r['variant']==v['variant'] for v in load('window-interventions.json')['rows']) else 'window-proxy.json')
    for r in a['positive_projection_stability']:finish('positive_'+r['variant'],dict(metric_gain_median=r['metric_gain']['median'],removed_initial_edges=r['initial_removed_edges'],behind_fraction=r['max_behind_fraction']),'positive-check.json')
    finding('m3ed-correspondence-selection-versus-coordinate-refinement-20261206',
        'M3ED savedCPUproxy,n1,same11movingpairs: CT3all step/GTmedian.8596,image-selectedCT3.9610,LKsamepoints.9686. Matcheddepth+spatial randomsubset mean|ratio-1|.0745 vsimage.0566;17%randomreplicatesasgood. Not pureLK-superiorityproof.',
        ['ct3_all_corrected_GT','ct3_corrected_GT','lk_proxy_corrected_GT','random_equal_count','random_depth_spatial'],
        'Selection matters more than coordinate refinement in this cohort; composition explains much of the gain. LKproxy uses lossy8.33Hzvideo,not original25HzLK. Diagnostic visibility differs from full BA edge history; no fullroute extrapolation.')
    finding('m3ed-independent-image-lk-residual-depth-bias-20261206',
        'M3ED7movingwindows,n1,52commonbirthpoints: nativeSGBM vsGT+imageLK source-depth has median+0.290px equivalentdisparity bias,88.46%positive; sigma_d=.5px. Bias remains without CT3targetcoordinates. Not independentLiDARtruth.',
        ['gauge_ct3_source','gauge_lk_proxy_source','gauge_ct3_refined_source'],
        'Sourcepixels identical; commonquality multiview gates fixed. GTpose/calibration and MP4 artifacts remain possible contributors. No GT-fitted new correction applied to odometry. Physical SGBM/calibration/surface origin is still open.')
    finding('m3ed-window-cost-prefers-short-metric-motion-20261206',
        'GTinitializedfixedR NumPyBAproxy,M3ED7windows,n1: native source+target depth movesmedianstep/GTto.91718 whilecostdecreases; image-support.94433,refinedcoords.96131. Positiveprojection check preservesmedians. Not originalCUDA or routeAPE.',
        ['window_all_both_corrected','window_image_both_corrected','window_refined_both_corrected','positive_window_all_both_corrected'],
        'Analytic Jacobian checked by central differences; exact noise-free metric recovery and projective scale invariance validated. Points/depth affect the optimum, not only convergence. Original lifecycle/weights not reproduced, no unique contribution percentages.')
    finding('m3ed-associated-depth-confidence-path-20261206',
        'SavednativeTrackedDepth.rows tests visualweight only>0;1,1e-3,1e-8 allactivate targetdepth whoseweightusesprecision+ownHuber. FixedRproxy downweight2Donly givesmedianstep/GT.87222 vsjoint2D+targetdepth.91121,native.91718. Codepath,not CUDAbenchmark.',
        ['visual_depth_confidence_path','window_soft_visual_corrected','window_soft_joint_corrected','window_all_both_corrected'],
        'Point-coordinate/association uncertainty is absent from target-depth likelihood. Raw visual-weight units are not a calibrated reliability probability; blindly multiplying them is not a validated fix. Both soft interventions do not beat native, so no change shipped.')
    question=dict(status='open',review='draft',date='2026-12-06',author='codex',claim='What physical source explains residual M3ED inverse-depth bias after independent image tracking: stereo matching, calibration or wrong pixel-to-surface association? Original PNG/depth/LiDAR and accepted BA edges needed.',
        based_on=['finding/m3ed-independent-image-lk-residual-depth-bias-20261206','finding/m3ed-correspondence-selection-versus-coordinate-refinement-20261206'],raw=[dict(kind='result',uri='proj://results/m3ed-root-cause-20261206/analysis.json')])
    put(ROOT/'kg/nodes/question/m3ed-residual-depth-bias-origin-20261206.md',question,'Cost-level mechanism localized; physical sensor-vs-association origin not uniquely identified. GPU unreachable directly and via BBA during user hour.')
    print('Recorded48completed CPUdiagnostics,4draftfindings,1openphysical-originquestion')

if __name__=='__main__':record()
