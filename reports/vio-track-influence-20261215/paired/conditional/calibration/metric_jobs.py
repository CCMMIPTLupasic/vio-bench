from batch import prepare
for i,ds in enumerate(['m3ed','sand','ponds'],11):
 modes={'singleMetric'+k:dict(kind='metric',**params) for k,params in {
  'Fixed':dict(constant=1.5),
  'Six':{},
  'Rot':dict(solver={'correct_rotation':True}),
  'Three':dict(solver={'parallax':3.}),
  'One':dict(one=True),
  'Forward':dict(forward=True),
  'Mid':dict(solver={'parallax':4.5,'correct_rotation':True}),
  'Long':dict(horizon=24.,solver={'correct_rotation':True}),
 }.items()}
 prepare('c'+str(i),ds,modes)
