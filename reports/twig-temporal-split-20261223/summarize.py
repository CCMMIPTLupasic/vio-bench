from stats_more import *
def main():
    rows=[];gains=[]
    for s in splits:
        records=read(s+'/out')+read(s+'/controls')
        for n in names:
            r={x['method']:x for x in records if x['route']==n}
            assert len(r)==6 and len(set(v['frames'] for v in r.values()))==1
            base=dict(route=n,series=s,frames=int(r['base']['frames']),platform='spot' if n.startswith('spot') else 'car')
            vals={k:float(v['ape']) for k,v in r.items()}
            for b,m in [('base','split'),('base','drift'),('base','raw'),('drift','split'),('scaled','split'),('sign_control','split'),('base','scaled')]:
                k=m+'_vs_'+b
                base[k]=100*(1-vals[m]/vals[b])
                for field in ('sim3','rpe'):
                    base[field+'_'+k]=100*(1-float(r[m][field])/float(r[b][field]))
                base['scale_'+k]=abs(float(r[m]['rescale'])-1)<abs(float(r[b]['rescale'])-1)
            rows.append(dict(**base,**vals))
    save('ape',rows)
    for group in ('all','held','held_full','car','spot','car_held','spot_held',*names):
        sel=[r for r in rows if group in ('all',r['platform'],r['route']) or (group in ('held','held_full',r['platform']+'_held') and r['series']!='first' and (group!='held_full' or r['frames']==84))]
        for k in ('split_vs_base','drift_vs_base','raw_vs_base','split_vs_drift','split_vs_scaled','split_vs_sign_control','scaled_vs_base'):
            a=np.array([r[k] for r in sel])
            med=lambda field:np.median([r[field+'_'+k] for r in sel])
            gains.append(dict(group=group,comparison=k,N=len(a),wins=sum(a>0),median=np.median(a),worst=a.min(),best=a.max(),median_rpe=med('rpe'),median_sim3=med('sim3'),scale_wins=sum(r['scale_'+k]for r in sel)))
            print(group,k,len(a),sum(a>0),np.round([np.median(a),a.min(),a.max(),med('rpe'),med('sim3')],3))
    save('changes',gains)
if __name__=='__main__':main()
