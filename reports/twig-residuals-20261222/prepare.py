from inputs import *
import json,base64,shutil
from transfer_klt import scale,params
def embedded(img):
    return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',img)[1]).decode()
def build():
    theta=params()
    examples=[];bundles={}
    for n in GT:
        series=[r for r in read('frames.csv')if r['route']==n and np.isfinite(float(r['pnp_deg']))]
        z=np.load('pixels/'+n+'.npz')['a']
        bundles[n]=[]
        for target in (.1,.5,1.):
            r=min(series,key=lambda v:abs(float(v['rank'])-target))
            i=int(r['frame']);g=z[(z[:,0]==i)&(z[:,11]>0)]
            _,risk=scale(g[:,6],g[:,7],theta)
            assert abs(float(r['risk'])-risk.mean())<1.e-5
            name=n+'_'+str(i)
            vals=np.c_[g[:,1:5],risk,g[:,6:8],g[:,9]]
            np.savetxt('panels/'+name+'.csv',vals,delimiter=',',header='x,y,u,v,score,fb,photo,epi',comments='')
            imgs=[]
            for j in [0,1]:
                src='panels/'+name+str(j)+'.png'
                if Path(src).is_file():img=cv2.imread(src,0)
                else:
                    img=frame(n,i+j);cv2.imwrite(src,img)
                imgs.append(embedded(img))
            bundles[n].append(dict(info=r,points=vals.round(4).tolist(),imgs=imgs))
            examples.append(r)
    save('examples.csv',examples)
    d={}
    for n in ALL+SPOT+NEW+['mh05']:
        z=np.load('series/'+n+'.npz')
        def encode(y):
            return [[round(float(v),5) if np.isfinite(v) else None for v in x]for x in y]
        d[n]={k:encode(z[k])for k in z.files}
        if n in GT:d[n]['risk']=encode(np.array([[float(r[key])for key in ('t','rank','pnp_deg','epi','dv')]for r in read('frames.csv') if r['route']==n]))
    mb=[]
    for n in ['Grove3','Urban2','RubberWhale','Urban3','Grove2','Hydrangea','Venus','Dimetrodon']:
        tr=[r for r in read('middle.csv')if r['scene']==n and r['accepted']=='1']
        a=np.array([[float(r[k])for k in 'x y vx vy gx gy epe fb photo'.split()]for r in tr])
        mb.append(dict(name=n,points=a.round(5).tolist(),imgs=[embedded(cv2.imread('panels/'+n+str(i)+'.png',0))for i in [0,1]]))
    Path('payload.json').write_text(json.dumps(dict(data=d,pairs=bundles,mb=mb),separators=(',',':'),allow_nan=False))
if __name__=='__main__':build()
