"""Optional extraction from rectified M3ED frames. Cached samples are in repeat/."""
from common import *
import os,cv2
cv2.setNumThreads(1)
def extract(n,start,num):
    a=load(n);root=Path(os.environ['FRAMES'])/n
    st=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    read=lambda t,c:cv2.imread(str(root/f'{start+t:05d}-{c}.png'),0)
    out=np.zeros(len(a['id']))
    for t in range(0,num,2):
        disparity=st.compute(read(t,0),read(t,1))/16.
        p=a['points'][a['points'][:,0]==t]
        x,y=p[:,1:3].astype(int).T
        z=disparity[y,x]
        np.testing.assert_allclose(np.where(z>.5,z+a['offset'],0),p[:,3]*float(a['fxB']),atol=1.e-5)
        rows=np.where((a['t']==t)&(a['age']<=9))[0]
        x,y=np.rint(a['target'][rows]).astype(int).T
        ok=(x>=0)&(x<640)&(y>=0)&(y<400)
        z=disparity[y[ok],x[ok]]
        out[rows[ok]]=np.where(z>.5,z+a['offset'],0.)
    np.savez_compressed('repeat/'+n,ix=a['ix'],d=out)
    print(n,(out>0).sum(),flush=True)
if __name__=='__main__':
    Path('repeat').mkdir(exist_ok=True)
    for line in Path('clips.txt').read_text().split():
        n,start,num=line.split(':')
        extract(n,int(start),int(num))
