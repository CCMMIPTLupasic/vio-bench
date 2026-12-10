import unittest
import numpy as np
from export_window import subset_queries


class ExportTests(unittest.TestCase):
    def test_padding_and_missing_birth_depth_are_removed_without_renumbering_ids(self):
        q=np.array([[0.,1,1],[0,2,2],[1,1,1]])
        depth=np.ones((2,4,4));depth[0,2,2]=0
        points={10:dict(valid=np.array([True,True]),xy=np.array([[1.,1],[2,2]])),
                11:dict(valid=np.array([True,False]),xy=np.array([[1.,1],[3,3]]))}
        queries,ids,indices=subset_queries(q,depth,points,10,2,128)
        self.assertEqual(ids.tolist(),[20,22]);self.assertEqual(indices.tolist(),[0,2])
        np.testing.assert_array_equal(queries,q[[0,2]])
        points[11]['valid'][0]=False
        self.assertEqual(subset_queries(q,depth,points,10,2,128)[1].tolist(),[20])

    def test_wrong_source_coordinates_fail_instead_of_sampling_another_point(self):
        q=np.array([[0.,1,1]]);points={0:dict(valid=np.array([True]),xy=np.array([[2.,2]]))}
        with self.assertRaises(ValueError):subset_queries(q,np.ones((2,4,4)),points,0,1,10)


if __name__=='__main__':unittest.main()
