from pathlib import Path
import numpy as np,zipfile,io,sys,csv
root=Path(__file__).resolve().parent
cal=root.parent/'vio-track-influence-20261215/paired/conditional/calibration'
sys.path.insert(0,str(root.parent/'twig-scale-20261220'))
from replay import load,e,save,independent,vw,patch,with_prior
from scale_bias import marginal
runs={'m3ed':(11,'Tree','lidarA'),'sand':(12,'Sand','lidarB'),'ponds':(13,'Ponds','lidarC'),'city':(20,'City','lidarD')}
def archived(n,file='offset.txt',variant='Six'):
 with zipfile.ZipFile(cal/'final.zip') as ar:
    return np.loadtxt(io.BytesIO(ar.read(f'c{runs[n][0]}/{n}-singleMetric{variant}/'+file)))
def lid(n):
 _,key,tag=runs[n]
 with zipfile.ZipFile(cal/('depth'+key+'.zip')) as ar:
    z=np.load(io.BytesIO(ar.read(tag+'/samples.npz')))['a']
    v=z[(z[:,4]>=5)&(z[:,5]<1.1)]
    return np.array([[x[0,9],np.median(x[:,3]-x[:,2]),np.median(x[:,3])] for x in np.split(v,np.where(np.diff(v[:,9]))[0]+1) if len(x)>=10])
