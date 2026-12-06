"""Register saved-data root-cause diagnostics before computing any new scores."""
import hashlib,json,subprocess
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'
OUT.mkdir(exist_ok=True)
variants=['geometry','image_tracks']+[f'{track}_{depth}_{rotation}' for track in ('ct3','lk_proxy','ct3_refined') for depth in ('corrected','raw') for rotation in ('GT','gyro')]
config=dict(where='UserMac CPU-only numpy/scipy/OpenCV,4threads; noGPU/noNN',
 code='tools/m3ed_root_cause; sourceSHA and existing packet hashes captured in setup.json',
 data='Eight previously frozen12frame M3ED windows171,201,301,501,751,901,971,1025; graph8.33Hz. Same existing SP queries/CT3 predictions.',
 inputs='Saved left640x400 MP4 proxy+verified frame mapping; original source/target SGBM inverse depths; separate GTcamera poses and causal fullgyro rotations.',
 sensors='OVC rectified left, SGBM stereo depth; no new right images; accelOFF. LK proxy runs8.33Hz on lossyvideo,NOT original25HzLK.',
 method='Geometry: GTepipolar and heldout multiview residual. Tracks: originalCT3 vs causalLK fromsamequeries vs imageLK refinement seededCT3; FB<.35px,17x17,levels3.',
 intervention='Pairwise fixedR translation only,3trackx2depthx2R. Depth native rho vs rho-1.5/fb. Rotations GT oracle vs savedgyro. Identical intersected valid points across all12arms.',
 eval='Pairs birth0..5,target birth+1,+3,+6 withinwindow; >=10points. Huber2px solve,nfev<=60. Report alongGTtranslation ratio and direction/error; no trajectoryAPE claim.',
 selection='All8frozenwindows inclstationary; report allpairs. GTtranslation>=.1m only for ratio, noGTselected tracker or depth. Geometry rawallvisible plus commonpair support.',
 limits='Localdiagnostics<=15min compute,zeroGPU/billedresources. GT oracle ONLY diagnoses; not a deployable method or online result.',
 identifiability='GT+sameCT3triangulation is NOT independentdepth truth. Epipolar checks cannot detect all along-line coherent flowbias. MP4compression/nativecadence confound explicitly retained.',
 authorization='06Dec user requests localizeM3ED rootcause and test weakpointtracking hypothesis')
files=[ROOT/'results/m3ed-sparse-stereo-20261205/runtime'/f for f in ('method-input.npz','evaluation-only.npz')]+[ROOT/'results/baseline-suite-20261127/m3ed-error-components/inputs'/f for f in ('ride.mp4','video-frame-map.csv','video-export-result.json')]
setup=dict(config=config,variants=variants,input_SHA256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),kg_sync='Attempted before editing: offline, ssh No user exists for uid501; local writes retained, no overwrite of remote')
(OUT/'setup.json').write_text(json.dumps(setup,indent=2,ensure_ascii=False))
for v in variants:
 node=dict(status='planned',review='draft',date='2026-12-06',author='codex',config=dict(config,variant=v),
  based_on=['finding/m3ed-lk-tracker-lower-scale-error-and-resources-20261130','finding/m3ed-fixed-tracks-sparse-stereo-source-and-coverage-20261205'],
  raw=[dict(kind='setup',uri='proj://results/m3ed-root-cause-20261206/setup.json')])
 text='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nPreregistered before scores. Root-cause diagnostic, not new full VO.\n'
 assert len(text.encode())<=3000,(v,len(text.encode()))
 p=ROOT/'kg/nodes/exp'/f'm3ed-rootcause-{v.replace("_","-").lower()}-20261206.md';assert not p.exists();p.write_text(text)
print('Registered',len(variants),'CPUdiagnostics; KGoffline preserved')
