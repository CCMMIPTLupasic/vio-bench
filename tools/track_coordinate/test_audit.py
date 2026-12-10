import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from temporal import temporal_report
from test_coordinate_image import scene


class AuditTests(unittest.TestCase):
    def test_temporal_prediction_cannot_use_offsets_admitted_after_the_scored_prediction(self):
        rows=[dict(point=7,source=0,target=t,prediction=20 if t<=3 else t+1,
                   raw=[0.,0.],image_xy=[float(t),0.],accepted=True) for t in range(1,6)]
        out=temporal_report(rows,permutations=0)
        self.assertIsNone(out['prediction']['first3_mean_mse'])
        self.assertEqual(out['prediction']['unavailable_future_observations'],2)

    def test_temporal_history_deduplicates_revised_predictions_before_scoring(self):
        rows=[]
        for t in range(1,9):
            row=dict(point=7,source=0,target=t,prediction=t+1,raw=[0.,0.],image_xy=[float(t),0.],accepted=True)
            rows.append(row);rows.append(dict(row,prediction=20,image_xy=[100.,0.]))
        out=temporal_report(rows,permutations=10)
        self.assertEqual(out['unique_observations'],8);self.assertEqual(out['eligible_tracks'],1)
        self.assertAlmostEqual(out['prediction']['first3_mean_mse']/out['prediction']['zero_mse'],9/19)
        conflicting=[rows[0],dict(rows[0],image_xy=[-10.,0.])]
        with self.assertRaises(ValueError):temporal_report(conflicting,permutations=0)

    def test_actual_image_audit_cli_preserves_input_and_reports_known_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);a,b=scene();video=np.stack([a]+[b]*9);rgb=np.repeat(video[...,None],3,axis=-1)
            q=np.array([[0.,55.,55.]]);raw=np.broadcast_to([62.,50.],(10,1,2)).copy();raw[0,0]=[55.,55.]
            source=root/'input.npz';np.savez_compressed(source,video=rgb,depth_z_m=np.ones(video.shape,np.float32)*2,
                intrinsics=np.array([[40.,0,55.],[0,40.,55.],[0,0,1.]]),queries=q,point_ids=np.array([7]),
                timestamps_s=np.arange(10)*.1,depth_convention=np.array('optical_z_m'),image_geometry=np.array('rectified_pinhole'),
                ct3_reference_uv=raw,ct3_reference_visibility=np.ones((10,1)))
            before=source.read_bytes();config=root/'config.json';config.write_text('{"search_radius":12}')
            cli=Path(__file__).with_name('audit.py')
            p=subprocess.run([sys.executable,str(cli),'--input',str(source),'--config',str(config),'--out',str(root/'out')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr);self.assertEqual(source.read_bytes(),before)
            report=json.loads((root/'out/summary.json').read_text());self.assertEqual(report['GPU_jobs'],0)
            self.assertGreaterEqual(report['accepted'],5)
            with np.load(root/'out/observations.npz') as z:
                delta=z['image_xy'][z['accepted']]-z['raw_xy'][z['accepted']]
                np.testing.assert_allclose(np.median(delta,axis=0),[-3.,2.],atol=.25)


if __name__=='__main__':unittest.main()
