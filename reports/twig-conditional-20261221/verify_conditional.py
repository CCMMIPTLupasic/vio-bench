from fit_conditional import *
from pathlib import Path
def main():
    rows=read('ape.csv')+read('gate.csv')+read('transfer.csv')+read('propagated.csv')
    rows.extend({k:r[k] for k in rows[0]} for r in read('starts.csv') if r['model'].startswith('combo_') and float(r['fraction'])==0.)
    assert len(rows)==len(set((r['route'],r['model']) for r in rows))==30*7
    base={r['route']:float(r['ape']) for r in rows if r['model']=='strict'}
    assert sum(int(x['paired']) for x in rows if x['model']=='strict')==8156
    for n in routes:
        subset=[x for x in rows if x['route']==n]
        assert len(set((x['poses'],x['paired']) for x in subset))==1
    for r in rows:r['delta_pct']=100*(float(r['ape'])/base[r['route']]-1.)
    save('results.csv',rows)
    for r in read('coefficients.csv'):
        assert r['route'] not in r['training'].split()
        if r['hold']=='family':assert not any(family[n]==family[r['route']] for n in r['training'].split())
    score={(r['route'],r['task'],r['hold'],r['features'],r['model']):float(r['nll']) for r in read('cv.csv')}
    summaries=[]
    for task in tasks:
        for hold in ('route','family'):
            for tag in ('motion','vibration','scene','all') if hold=='route' else ['all']:
                diff=[score[n,task,hold,'flat','T']-score[n,task,hold,tag,'T'] for n in routes]
                summaries.append(dict(task=task,hold=hold,features=tag,better=sum(u>0 for u in diff),median_gain=np.median(diff),**dict(zip(routes,diff))))
            print(task,hold,'L beats N',sum(score[n,task,hold,'all','L']<score[n,task,hold,'all','N'] for n in routes))
    save('summary.csv',summaries)
    for tag in ('acc_hf','gyro_hf'):
        for file,cols in [('mixture.csv',['global_N_minus_L','local_N_minus_L','lag_N_minus_L']),('packets.csv',['local','lagged','rolling','past'])]:
            q=[r for r in read(file) if r['task']==tag]
            assert len(q)==21
            print(tag,[(key,sum(float(r[key])<0 for r in q)) for key in cols])
    for n in routes:
        d=dataset(n)
        assert np.isfinite(d['raw']).all()
        for task in tasks:
            assert len(d[task+'_idx'])==len(d[task])
            assert np.isfinite(d[task]).all()
    print('Checks passed:',len(rows),'full results')
if __name__=='__main__':main()
