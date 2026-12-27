from pathlib import Path
p=Path('effects.py')
s=p.read_text().replace('hz=1/clock','hz=(len(t)-1)/(t[-1]-t[0])')
s=s.replace('            summary={}', '''            summary={}
            # A common rotation fitted on the no-spread stream, applied to all
            # local motion vectors. Preserve any orientation compensation.
            ref=np.column_stack([np.interp(t,gt[:,0],col) for col in gt[:,1:4].T])
            supported=(t>=gt[0,0])&(t<=gt[-1,0])
            x,y=positions['base'][supported],ref[supported]
            align,_=Rotation.align_vectors(y-y.mean(0),x-x.mean(0))''')
s=s.replace("                errors={}","                errors={}\n                vector={}")
s=s.replace("                    errors[k]=err","""                    errors[k]=err
                    vector[k]=np.linalg.norm(align.apply(xyz[b]-xyz[a])-(ref[b]-ref[a]),axis=1)
                    summary[k]['vector_'+duration+'_mm']=1000*vector[k].mean()""")
s=s.replace('                        errors[key]=np.mean','                        vector[key]=np.mean([vector[\'local-\'+key+str(i)] for i in range(4)],axis=0)\n                        errors[key]=np.mean')
s=s.replace('period_s=float(np.median(t[b]-t[a])),**blocks', 'period_s=float(np.median(t[b]-t[a])),vector_gain_mm=float(1000*(vector[src]-vector[dst]).mean()),**blocks')
p.write_text(s)
