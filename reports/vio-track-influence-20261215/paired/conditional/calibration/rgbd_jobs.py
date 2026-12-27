from batch import prepare
for i,ds in enumerate(['grass2','grass1','rough'],21):
 modes=dict(Raw={},Quadratic=dict(noise='fixed'),Adaptive=dict(noise='auto'),Z=dict(model='z'),Inv=dict(model='inverse'))
 for model,tag,size in [('z','Z',.10),('inverse','Inv',.01)]:
  for sign,label in [(1,'P'),(-1,'N')]:
   for method,correction in [('Raw',None),('Auto',model)]:
    modes[method+tag+label]=dict(model=correction,error={model:sign*size})
 for method,model in [('Raw',None),('Auto','z')]:
  modes[method+'Scale']=dict(model=model,error={'scale':1.10})
 prepare('c'+str(i),ds,{'single'+k:dict(kind='rgbd',**params) for k,params in modes.items()})
