"""Experimental port of the historical +1.5 px correction to the same M3ED camera model."""
def apply_camera_offset():
    import numpy as np
    from tools.native_joint.stereo_input import StereoReader
    load=StereoReader.load
    def corrected(self,stamp,name,left=None):
        rho,precision=load(self,stamp,name,left)
        base=self.provider
        if not hasattr(self,'offset_verified'):
            assert not base.identity.get('depth_geometry'), 'would calibrate twice'
            assert self.settings['ndisp']==128 and self.fomo is False
            assert np.isclose(self.fb,63.45581447888104) and tuple(rho.shape)==(400,640)
            assert np.allclose([base.intrinsics[k] for k in ('fx','fy','cx','cy')],[528.7270596151636,528.7270596151636,319.5,199.5])
            assert base.noise['noise_model']=='disparity'
            print('APPLY_M3ED_OFFSET_1.5',flush=True)
            self.offset_verified=True
        pixels=precision>0
        z=rho[pixels].astype(np.float64)+1.5/self.fb
        w=precision[pixels]
        ok=(z>1/base.noise['z_max'])&(z<1/base.noise['z_min'])&(w>0)
        rho[pixels]=np.where(ok,z,0)
        precision[pixels]=np.where(ok,w,0)
        return rho,precision
    StereoReader.load=corrected
