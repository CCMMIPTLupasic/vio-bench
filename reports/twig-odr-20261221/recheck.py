import numpy as np,csv
def get(x):
    with open(x+'.csv') as f:return list(csv.DictReader(f))
for before,after in [('result/lidar_old','lidar_summary'),('result/sub_before','substitution')]:
 A,B=get(before),get(after)
 assert len(A)==len(B)
 for a,b in zip(A,B):
  for key in a:
   if a[key]!=b[key]:np.testing.assert_allclose(float(a[key]),float(b[key]),atol=1.e-8)
print('Numeric check passed')
