from clouds import *
import json
D={}
for n in routes:
    D[n]={}
    for k in fields(n):
        t,x,y=observations(n,k);z=np.c_[x,y,t];z=z[np.isfinite(z).all(1)]
        D[n][k]=np.round(z,6).tolist()
obj=dict(data=D,names=names,stats=read('clouds'),bins=read('bins'))
Path('TWIG-clouds.html').write_text(Path('viewer.tpl').read_text().replace('__MODEL__',json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))))
