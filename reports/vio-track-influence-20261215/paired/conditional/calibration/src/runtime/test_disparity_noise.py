"""CPU checks of physical disparity uncertainty, provenance and CLI wiring."""
import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np,yaml
sys.path.insert(0,str(Path(__file__).resolve().parent))
from registered_depth import inverse_depth_prior
from temporal_depth import TrackedDepth
from rgbd_inputs import RGBDSequence,sha256
from test_rgbd_inputs import fixture,pack,ROOT


class DisparityNoiseTests(unittest.TestCase):
    def test_known_disparity_perturbation_and_distance_independent_precision(self):
        fb=40.;sigma=.5;kwargs=dict(z_min=.3,z_max=30.,sigma_abs_m=.03,sigma_rel=.02,
            noise_model='disparity',stereo_fb=fb,sigma_disp_px=sigma)
        for z in [1.,2.,10.,20.]:
            depth=np.full((8,8),z,np.float32);rho,w=inverse_depth_prior(depth,**kwargs)
            # Independent physical construction: perturb disparity, convert to Z,
            # then back to inverse Z. A 1sigma shift must be normalized to one.
            perturbed_z=fb/(fb/z+sigma)
            self.assertAlmostEqual((1/perturbed_z-1/z)*float(np.sqrt(w[4,4])),1.,places=5)
            self.assertAlmostEqual(float(w[4,4]),6400.)
            sampled=TrackedDepth(lambda f:(rho,w)).sample(np.array([0]),np.array([[4.,4.]]))
            self.assertAlmostEqual(float(sampled[1][0]),6400.)
        _,capped=inverse_depth_prior(depth,**kwargs,max_precision=100.)
        self.assertEqual(float(capped[4,4]),100.)

    def test_invalid_calibration_noise_and_missing_depth(self):
        kwargs=dict(z_min=.3,z_max=20.,sigma_abs_m=.03,sigma_rel=.02,noise_model='disparity')
        for fb,sigma in [(None,.5),(0,.5),(-1,.5),(np.inf,.5),(40,0),(40,np.nan)]:
            with self.assertRaises(ValueError):inverse_depth_prior(np.ones((8,8)),**kwargs,stereo_fb=fb,sigma_disp_px=sigma)
        rho,w=inverse_depth_prior(np.full((8,8),np.nan),**kwargs,stereo_fb=40.)
        self.assertFalse(rho.any());self.assertFalse(w.any())


class DisparityInputTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root,self.depth,self.stamps=fixture(temp.name);pack(self.root,self.depth)

    def reader(self,**kwargs):return RGBDSequence(self.root,z_max=20.,**kwargs)

    def edit_manifest(self,edit):
        path=self.root/'depth-manifest.json';m=json.loads(path.read_text());edit(m);path.write_text(json.dumps(m))

    def stereo_manifest(self):
        p=self.root/'intrinsics.yaml';I=yaml.safe_load(p.read_text());I['baseline_m']=.1;p.write_text(yaml.safe_dump(I))
        self.edit_manifest(lambda m:(m['calibration_and_index'].update({'intrinsics.yaml':sha256(p)}),m['source'].update(fb=1.2,sgbm={'sigma_assumed':True})))

    def test_declared_stereo_identity_and_cli(self):
        with self.assertRaisesRegex(ValueError,'declared SGBM'):self.reader(noise_model='disparity')
        self.stereo_manifest();r=self.reader(noise_model='disparity');rho,w=r.load(self.stamps[0],f'{self.stamps[0]}.png')
        self.assertAlmostEqual(float(w[4,4]),(1.2/.5)**2,places=5)
        self.assertNotEqual(r.identity,self.reader().identity)
        self.assertNotEqual(r.identity,self.reader(noise_model='disparity',sigma_disp_px=1.).identity)
        cmd=[sys.executable,str(ROOT/'methods/leapvo/leap_stereo.py'),'--asl',str(self.root),'--mode','rgbd','--stride','1','--z-max','20','--preflight-only','--rgbd-depth-observations','tracked','--depth-noise-model','disparity']
        result=subprocess.run(cmd,capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('disparity',result.stdout)
        self.edit_manifest(lambda m:m['source'].update(fb=12.))
        with self.assertRaisesRegex(ValueError,'matching stereo'):self.reader(noise_model='disparity')

    def test_recorded_zed_requires_hashed_stereo_calibration_declaration(self):
        self.stereo_manifest()
        def declare(m):
            m['source'].pop('sgbm')
            m['source']['stereo_depth']=dict(provider='recorded_zed_sdk',calibration_sha256=sha256(self.root/'intrinsics.yaml'))
        self.edit_manifest(declare)
        reader=self.reader(noise_model='disparity')
        _,w=reader.load(self.stamps[0],f'{self.stamps[0]}.png')
        self.assertAlmostEqual(float(w[4,4]),5.76,places=5)
        self.edit_manifest(lambda m:m['source']['stereo_depth'].update(calibration_sha256='wrong'))
        with self.assertRaises(ValueError):self.reader(noise_model='disparity')

if __name__=='__main__':unittest.main()
