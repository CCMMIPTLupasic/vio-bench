from batch import prepare
for i,ds in enumerate(['m3ed','sand','ponds'],24):
 modes={}
 for name in ['jump','wave','yaw','yawneg','vertical','scale']:
  for kind in ['Auto','Fixed']:
   cfg=dict(kind='metric')
   if kind=='Fixed':cfg['constant']=1.5
   if name=='scale':cfg['scale']=1.10
   else:cfg['pattern']=name
   modes['single'+kind+name.title()]=cfg
 for repeat in range(2):modes['singleRepeat'+str(repeat)]=dict(kind='metric')
 prepare('c'+str(i),ds,modes)
