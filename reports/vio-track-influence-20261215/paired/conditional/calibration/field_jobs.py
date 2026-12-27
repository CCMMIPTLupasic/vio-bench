from batch import prepare
for i,ds in enumerate(['m3ed','sand','ponds','city'],31):
    mode={'kind':'field'}
    if ds=='city':mode['fb']=63.49531020162751
    prepare('c'+str(i),ds,{'singleField':mode})
