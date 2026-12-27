import tempfile
from pathlib import Path
import unittest
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from score_frontend import evaluate


class FrontendEvaluationTests(unittest.TestCase):
    def test_metric_scale_error_cannot_be_hidden_by_shape_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);asl=p/'data';out=p/'out';(asl/'mav0/cam0').mkdir(parents=True);out.mkdir()
            t=np.linspace(0,10,101);pos=np.column_stack([np.sin(t),np.cos(t*.7),t*.5])
            R=Rotation.from_euler('xyz',[.2,-.3,.4]);arm=np.array([.2,.1,-.3])
            q=np.tile([0,0,0,1.],(len(t),1))
            est=np.column_stack([t,2*pos,q]);gt=np.column_stack([t,R.apply(pos+arm)+[3,4,5],np.tile(R.as_quat(),(len(t),1))])
            np.savetxt(out/'traj_tum.txt',est);np.savetxt(asl/'gt_tum.txt',gt)
            (asl/'intrinsics.yaml').write_text(yaml.safe_dump({'T_imu_rect':np.eye(4).tolist()}))
            (asl/'lever.yaml').write_text(yaml.safe_dump({'prism':{'position_in_imu':arm.tolist()}}))
            (asl/'mav0/cam0/data.csv').write_text('#timestamp,filename\n'+''.join(f'{i},frame.png\n' for i in range(len(t))))
            result=evaluate(asl,out,'m3ed')
            self.assertGreater(result['ape_se3_rmse_m'],.5)
            self.assertLess(result['shape']['ape_shape_rmse_m'],1e-8)
            self.assertAlmostEqual(result['shape']['scale_fitted_using_gt'],.5,places=8)
            self.assertAlmostEqual(result['speed']['3s']['ratio_med'],2,places=8)
            self.assertEqual(result['coverage'],1.)
            self.assertLess(result['orientation_rmse_deg'],1e-10)
            # Intentional decimation covers the selected sequence; it is not a
            # tracking failure. Its metric scale must still be evaluated.
            np.savetxt(out/'traj_tum.txt',est[::2])
            sparse=evaluate(asl,out,'m3ed',input_stride=2)
            self.assertEqual(sparse['coverage'],1.)
            self.assertEqual(sparse['prepared_frames'],101)
            self.assertEqual(sparse['selected_frames'],51)
            self.assertGreater(sparse['ape_se3_rmse_m'],.5)
            self.assertAlmostEqual(sparse['speed']['3s']['ratio_med'],2.,places=8)


if __name__=='__main__':unittest.main()
