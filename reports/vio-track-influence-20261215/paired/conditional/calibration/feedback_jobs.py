from batch import prepare
for i,ds in enumerate(['m3ed','sand','ponds','city'],27):
 modes={}
 for key,value in [('Six',0.),('N1',-1.),('P1',1.),('N05',-.5),('P05',.5)]:
  modes['singleFeed'+key]=dict(kind='feedback',dx=value)
 if ds!='city':
  for pat in ['jump','wave','yaw','yawneg','vertical']:
   modes['singleFeed'+pat.title()]=dict(kind='feedback',pattern=pat)
 else:
  for v in modes.values():v['fb']=63.49531020162751
 prepare('c'+str(i),ds,modes)
