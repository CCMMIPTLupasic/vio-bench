from experiment import *
import cv2
cv2.setNumThreads(1)
def extract(n,start,num):
    a=load(n);root=Path(os.environ['FRAMES'])/n
    st=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    read=lambda t,c:cv2.imread(str(root/f'{start+t:05d}-{c}.png'),0)
    o=a['obs'];ids=o[:,0].astype(int)
    out=np.zeros(len(ids));corrected=out.copy()
    v,normals,_=prior(a)
    new=o[:,2:4].copy();new[a['ix']]-=v[:,None]*normals
    for t in range(0,num,2):
        disparity=st.compute(read(t,0),read(t,1))/16.
        rows=np.where((o[:,1]==t)&(t-a['points'][ids,0]<=9))[0]
        for xy,D in ((o[:,2:4],out),(new,corrected)):
            x,y=np.rint(xy[rows]).astype(int).T
            ok=(x>=0)&(x<640)&(y>=0)&(y<400)
            z=disparity[y[ok],x[ok]]
            D[rows[ok]]=np.where(z>.5,z+a['offset'],0.)
    np.testing.assert_array_equal(out[a['ix']],np.load('repeat/'+n+'.npz')['d'])
    np.savez_compressed('samples/'+n,d=out,corrected=corrected[a['ix']])
    print(n,(out>0).sum(),flush=True)
if __name__=='__main__':
    Path('samples').mkdir(exist_ok=True)
    for line in Path('clips.txt').read_text().split():
        n,start,num=line.split(':')
        extract(n,int(start),int(num))
