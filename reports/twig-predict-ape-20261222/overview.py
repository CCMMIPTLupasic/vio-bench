from summary import *
dirs=['first','second','test']
def data(file='results'):
    rows=[dict(**r,split=d)for d in dirs for r in table(d+'/'+file+'.csv')]
    return rows
def column(rows,key,field='ape'):
    return np.array([float(r[field]) for r in rows if r['method']==key])
if __name__=='__main__':
    for file in ('results','diagnosis'):
        r=data(file);age=column(r,'age')
        main=[x for x in r if x['method']=='age'];full=np.array([v['frames']=='84' for v in main])
        cars=np.array([not v['route'].startswith('spot')for v in main])
        for method in dict.fromkeys(t['method'] for t in r):
            v=column(r,method);gain=(1-v/age)*100
            print(file,method,[(sum(gain[q]>0).item(),round(float(np.median(gain[q])),2))for q in (np.ones_like(full),full,cars,full&cars)])
        if file=='diagnosis':
            for key in main:print(key['split'],key['route'],key['frames'],*(round(float(key[k]),4)for k in ['ape','sim3','scale','length_ratio']))
    r=data('errors')
    for mode in ('bridge','slerp'):
        for selector in ('car','spot'):
            l=[t for t in r if t['mode']==mode and t['route'].startswith('spot')==(selector=='spot')]
            print(mode,selector,sum(float(v['adjusted'])<float(v['mae']) for v in l),[round(float(np.average([float(t[k])for t in l],weights=[int(t['N'])for t in l])),4)for k in ('mae','adjusted','bad','bad_adjusted')])
