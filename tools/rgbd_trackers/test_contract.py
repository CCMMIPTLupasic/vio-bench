"""Boundary checks: optical-Z, holes, IDs and competing model head contracts."""
import copy,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import contract


def clip():
    return dict(video=np.zeros((3,4,6,3),np.uint8),depth_z_m=np.full((3,4,6),2.,np.float32),
        intrinsics=np.array([[2.,0,1],[0,2,1],[0,0,1]]),queries=np.array([[0.,3,1],[1.,1,1]]),
        point_ids=np.array([17,42]),timestamps_s=np.array([0.,.1,.2]),
        depth_convention=np.array('optical_z_m'),image_geometry=np.array('rectified_pinhole'))


class ContractTests(unittest.TestCase):
    def test_optical_z_unprojection_and_missing_heads_are_explicit(self):
        data=contract.validate(clip());uv=np.array([[[3.,1],[1.,1]]]*3);z=np.ones((3,2))*2
        out=contract.pack_tracks(data,uv,z)
        np.testing.assert_array_equal(out['xyz_camera_m'][0,0],[2.,0.,2.])
        np.testing.assert_array_equal(out['point_ids'],[17,42]);self.assertNotIn('visibility',out);self.assertNotIn('confidence',out)
        self.assertFalse(out['geometry_valid'][0,1]);self.assertTrue(out['geometry_valid'][1,1])

    def test_invalid_depth_is_never_silently_filled_and_source_must_be_measured(self):
        d=clip();d['depth_z_m'][2,2,2]=0.;data=contract.validate(d)
        with self.assertRaisesRegex(ValueError,'holes'):contract.model_depth(data,'reject')
        filled=contract.model_depth(data,'nearest')
        self.assertEqual(filled[2,2,2],2.);self.assertEqual(data['depth_z_m'][2,2,2],0.)
        self.assertFalse(data['depth_valid'][2,2,2])
        d['depth_z_m'][0,1,3]=0.
        with self.assertRaisesRegex(ValueError,'source'):contract.validate(d)

    def test_rejects_wrong_units_bad_time_query_and_duplicate_identity(self):
        for field,value in [('depth_convention',np.array('range_m')),('timestamps_s',np.array([0.,.2,.1])),
            ('point_ids',np.array([17,17])),('queries',np.array([[.5,3,1],[1,1,1]]))]:
            d=clip();d[field]=value
            with self.assertRaises(ValueError):contract.validate(d)

    def test_native_heads_and_invalid_model_outputs_remain_separate(self):
        data=contract.validate(clip());uv=np.array([[[3.,1],[1.,1]]]*3);z=np.ones((3,2))*2
        vis=np.ones((3,2),bool);conf=np.full((3,2),.2)
        out=contract.pack_tracks(data,uv,z,visibility=vis,confidence=conf)
        np.testing.assert_array_equal(out['confidence'],conf);np.testing.assert_array_equal(out['visibility'],vis)
        z[2,0]=-1;uv[2,1,0]=99
        out=contract.pack_tracks(data,uv,z);self.assertFalse(out['geometry_valid'][2].any())
        with self.assertRaises(ValueError):contract.pack_tracks(data,uv,z,confidence=np.ones((2,2)))


if __name__=='__main__':unittest.main()
