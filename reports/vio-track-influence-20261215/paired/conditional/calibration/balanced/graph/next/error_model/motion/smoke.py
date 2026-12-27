from guard import decide
from replay import *
cv2.setNumThreads(1)
n='winter'
a=load(n,'main')
data=series(a)
h=np.load(folder.parent/'winter-main-checked.npz')['h']
path,flags=decide(data,h)
p,y,_=change(a,h,path,'switch')
ref=np.load('winter-main-guard.npz')
np.testing.assert_array_equal(flags,ref['allowed'])
np.testing.assert_allclose(p,ref['p'],atol=2.e-7,rtol=0.)
np.testing.assert_allclose(y,ref['y'],atol=2.e-7,rtol=0.)
print('Winter replay verified')
