from batch import prepare
for i,ds in enumerate(['m3ed','sand','ponds'],14):
 modes={'singleTrack'+style:dict(kind='tracks',style=style) for style in ['reverse','mid']}
 for dx,label in [(-1,'Left'),(1,'Right')]:
  modes['singleTrack'+label]=dict(kind='tracks',style='reverse',dx=dx)
 prepare('c'+str(i),ds,modes)
