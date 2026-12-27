import os,numpy as np,shutil
from stats import read
a=read('pathB'); m=a['meta']
valid=(a['rho']>0)&(a['age']==2)
frames,counts=np.unique(m['source'][valid],return_counts=True)
s=int(frames[np.argsort(counts)[len(counts)//2]])
print(s,counts.min(),np.median(counts),counts.max())
shutil.copyfile(os.environ['FRAMES']+'/m3ed/%05d-0.png'%(s-34),'inputs/frame%d.png'%s)
