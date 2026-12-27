from diagnostics import *
def both(n):
    v=load_runs(n)
    v.update(dict(np.load('result/'+n+'-compare.npz')))
    return v
if __name__=='__main__':
    a,e,f,s=analyze(both)
    for k,v in [('all_angles',a),('all_cases',e),('all_det',f),('all_steps',s)]:save(k+'.csv',v)
    print([x['model']for x in a if x['route']=='city'])
    for n in ROUTES[:4]:print(n,np.round([x['rmse']for x in a if x['route']==n],4))
    print('case',np.round([x['err']for x in e if x['route']=='city'],3))
