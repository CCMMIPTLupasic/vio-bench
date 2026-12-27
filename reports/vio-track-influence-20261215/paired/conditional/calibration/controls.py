from batch import prepare
for i,ds in enumerate(['m3ed','sand','ponds'],5):
 modes={'singlePacket':dict(kind='static',packet_static=1.5),'singleBA':dict(kind='static',static=1.5,packet_static=-1.5)}
 for dx,label in [(0,'Zero'),(-1,'Left'),(1,'Right')]:
  modes['singleFixed'+label]=dict(kind='static',static=1.5,dx=dx)
  modes['singleSum'+label]=dict(kind='joint',prec=10,packets=True,dx=dx)
 prepare('c'+str(i),ds,modes)
