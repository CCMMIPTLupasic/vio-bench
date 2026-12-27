import copy,json,tempfile,unittest
from pathlib import Path
from frontends import MeasurementCache

class NoiseAblationCacheTests(unittest.TestCase):
 def test_only_declared_noise_change_can_reuse_cache(self):
  with tempfile.TemporaryDirectory() as tmp:
   old=dict(schema=1,data={'images':'hash','depth':'hash'},seed=0,rgbd=dict(manifest_sha256='hash',sigma_abs_m=.03,sigma_rel=.02,edge_relative=.1))
   MeasurementCache(tmp,old,True);meta=Path(tmp)/'manifest.json';before=meta.read_bytes()
   new=copy.deepcopy(old);new['rgbd'].update(noise_model='disparity',sigma_disp_px=.5,stereo_fb=40.)
   with self.assertRaises(ValueError):MeasurementCache(tmp,new)
   MeasurementCache(tmp,new,allow_depth_noise_change=True)
   self.assertEqual(meta.read_bytes(),before)
   for field,value in [('edge_relative',.2),('manifest_sha256','different'),('sigma_abs_m',.04)]:
    bad=copy.deepcopy(new);bad['rgbd'][field]=value
    with self.assertRaises(ValueError):MeasurementCache(tmp,bad,allow_depth_noise_change=True)
   bad=copy.deepcopy(new);bad['data']['images']='different'
   with self.assertRaises(ValueError):MeasurementCache(tmp,bad,allow_depth_noise_change=True)

if __name__=='__main__':unittest.main()
