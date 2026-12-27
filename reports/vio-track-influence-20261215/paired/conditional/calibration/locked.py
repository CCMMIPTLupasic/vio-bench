from batch import prepare
from pathlib import Path
import zipfile,io,json
for i,ds in enumerate(['m3ed','sand','ponds','city'],17):
 modes={}
 if ds=='city':
  for k,params in [('Raw',{}),('Fixed',{'static':1.5})]:
   modes['single'+k]=dict(kind='static',**params)
  modes['singleMetricFixed']=dict(kind='metric',constant=1.5)
  modes['singleMetricSix']=dict(kind='metric')
 for value,label in [(-1.,'N1'),(1.,'P1'),(-.5,'N05'),(.5,'P05')]:
  modes['singleMetric'+label]=dict(kind='metric',dx=value)
  modes['singleBase'+label]=dict(kind='metric',constant=1.5,dx=value)
 for value,label in [(-1.,'N1'),(1.,'P1')]:
  modes['singleAdd'+label]=dict(kind='metric',inject=value)
 if ds!='city':
  modes['singleTESO']=dict(kind='external')
 if ds=='city':
  for v in modes.values():v['fb']=63.49531020162751
 prepare('c'+str(i),ds,modes)
