"""One sparse owner shared by current birth sampling and target-depth requests."""
import json
from pathlib import Path
import numpy as np
from sparse_stereo import SparseStereo


def install(slam,rgbd,args,times):
 setup=json.loads((Path(args.out).parent/'setup.json').read_text());case=json.loads(Path(__file__).with_name('case.json').read_text())
 bank=SparseStereo(case['stereo_source'],args.points_in,rgbd.intrinsics['fx']*rgbd.intrinsics['baseline_m'],args.z_max,args.out,setup['family'])
 np.testing.assert_allclose(np.array([r[0] for r in bank.rows['cam0']])*1e-9,times,atol=1e-7,rtol=0)
 original=slam.tracked_depth.sample
 def sample(frames,xy):
  nr,np_,_=original(frames,xy)
  return bank.sample(frames,xy,nr,np_)
 slam.tracked_depth.sample=sample
 slam.frontend_stats['sparse_stereo_variant']=setup['family']
 return bank
