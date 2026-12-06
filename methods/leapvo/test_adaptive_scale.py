import copy,math,unittest
import numpy as np
from scipy.spatial.transform import Rotation
from adaptive_scale import ScaleConfig,ScaleMonitor,ScaleSchedule,window_observations


def observation(s,sigma=.02,residual=.02):
 return dict(success=True,at_scale_bound=False,scale=s,data_only_scale_sigma_proxy=sigma,
             scale_excitation_fraction=.8,residual_vector_median_mps=residual)


class AdaptiveScaleTests(unittest.TestCase):
 def test_consistent_windows_accumulate_but_never_infinite_confidence(self):
  m=ScaleMonitor();rs=[m.update(15*(i+1),15*i,15*(i+1),observation(s)) for i,s in enumerate((.934,.927,.940))]
  self.assertLess(rs[0]['confidence'],rs[1]['confidence']);self.assertLess(rs[1]['confidence'],rs[2]['confidence']);self.assertLess(rs[-1]['confidence'],1.)
  self.assertAlmostEqual(rs[-1]['scale'],.934,delta=.01);self.assertEqual(rs[-1]['consistent_streak'],3)
 def test_large_change_reduces_confidence(self):
  m=ScaleMonitor()
  for i in range(5):before=m.update(15*(i+1),15*i,15*(i+1),observation(.934))
  after=m.update(90,75,90,observation(1.5));self.assertLess(after['confidence'],before['confidence']);self.assertGreater(after['disagreement_log_sigma'],0)
 def test_age_raises_variance_and_relaxes_towards_stereo(self):
  m=ScaleMonitor();a=m.update(15,0,15,observation(.934));b=m.snapshot(75)
  self.assertLess(b['confidence'],a['confidence']);self.assertGreater(b['log_sigma'],a['log_sigma']);self.assertLess(abs(b['fused_log_mean']),abs(a['fused_log_mean']))
 def test_missing_or_unobservable_window_cannot_increase_confidence(self):
  m=ScaleMonitor();a=m.update(15,0,15,observation(.934));f=observation(.934);f['data_only_scale_sigma_proxy']=None
  b=m.update(30,15,30,f);self.assertFalse(b['accepted']);self.assertLess(b['confidence'],a['confidence']);self.assertEqual(b['age_s'],15)
 def test_repeated_and_overlapping_windows_rejected(self):
  m=ScaleMonitor();m.update(15,0,15,observation(.934))
  with self.assertRaises(ValueError):m.update(15,0,15,observation(.934))
  with self.assertRaises(ValueError):m.update(25,10,25,observation(.934))
 def test_before_measurement_no_correction(self):
  self.assertFalse(ScaleMonitor().snapshot(0)['apply'])
 def test_schedule_never_reads_future_window(self):
  m=ScaleMonitor();r=[m.update(15*(i+1),15*i,15*(i+1),observation(s)) for i,s in enumerate((.934,1.2))]
  p=dict(schema=1,reference='uncorrected_frozen_stereo',config=vars(ScaleConfig()),records=r);a=ScaleSchedule(p)
  changed=copy.deepcopy(p);changed['records'][1]['scale']=.6;b=ScaleSchedule(changed)
  self.assertEqual(a.at(20),b.at(20));self.assertFalse(a.at(14.9)['apply']);self.assertTrue(a.at(15)['apply'])
 def test_backend_control_preserves_controller_and_changes_only_uncertainty(self):
  m=ScaleMonitor();r=[m.update(15,0,15,observation(.934))]
  p=dict(schema=1,reference='uncorrected_frozen_stereo',config=vars(ScaleConfig()),records=r);soft=ScaleSchedule(p).at(20)
  p['backend_mode']='fixed_mean_control';control=ScaleSchedule(p).at(20)
  for k in ('confidence','fused_log_mean','source_window_end_s','age_s'):self.assertEqual(soft[k],control[k])
  self.assertEqual(control['fused_log_sigma'],1e-4);self.assertLess(control['fused_log_sigma'],soft['fused_log_sigma'])
 def test_synthetic_window_fit_and_prefix_causality(self):
  t=np.arange(0,46,.05);p=np.column_stack([2*np.sin(.4*t),np.sin(.7*t),.2*np.sin(.3*t)])
  acc=np.column_stack([-.32*np.sin(.4*t),-.49*np.sin(.7*t),-.018*np.sin(.3*t)+9.80665]);q=Rotation.identity(len(t)).as_quat();imu=np.c_[t,acc]
  a=window_observations(t,p/1.17,q,np.zeros(3),imu);self.assertEqual(len(a),3);self.assertAlmostEqual(a[0]['fit']['scale'],1.17,delta=.02)
  pp=p/1.17;pp=pp.copy();pp[t>15]+=100;ii=imu.copy();ii[t>15,1:]+=100
  b=window_observations(t,pp,q,np.zeros(3),ii);self.assertEqual(a[0],b[0])
 def test_constant_velocity_never_becomes_confident(self):
  t=np.arange(0,31,.05);p=np.c_[t,t*0,t*0];q=Rotation.identity(len(t)).as_quat();imu=np.c_[t,t*0,t*0,t*0+9.80665]
  r=window_observations(t,p,q,np.zeros(3),imu);self.assertTrue(all(not x['accepted'] for x in r));self.assertTrue(all(x['confidence']==0 for x in r))
 def test_invalid_configuration_and_noncausal_observation(self):
  with self.assertRaises(ValueError):ScaleConfig(period_s=5)
  with self.assertRaises(ValueError):ScaleMonitor().update(14,0,15,observation(1.))

if __name__=='__main__':unittest.main()

class CachedPrefixTests(unittest.TestCase):
 def test_processing_stop_preserves_full_time_input(self):
  import ast
  from pathlib import Path
  tree=ast.parse((Path(__file__).parent/'leap_stereo.py').read_text());f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='processing_frame_count');ns=dict(np=np);exec(compile(ast.Module(body=[f],type_ignores=[]),'processing-count','exec'),ns)
  t=np.arange(100.,130.,.1);original=t.copy();fn=ns['processing_frame_count'];self.assertEqual(fn(t),len(t));self.assertGreater(fn(t,22),200);self.assertLess(fn(t,22),len(t));np.testing.assert_array_equal(t,original)
  with self.assertRaises(ValueError):fn(t,0)
