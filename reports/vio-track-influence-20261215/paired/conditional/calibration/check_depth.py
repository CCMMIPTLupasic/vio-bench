import io,zipfile,sys,json,numpy as np,csv
def read(zfile,name):
 with zipfile.ZipFile(zfile) as z:
  m=json.loads(z.read(name+'/summary.json'))
  with np.load(io.BytesIO(z.read(name+'/samples.npz'))) as f:
   a=f['a'];counts=f['counts'];fb=float(f['fb'])
 assert (a.shape==(m['n'],11)) and np.isfinite(a).all()
 np.testing.assert_allclose(np.median(a[:,3]-a[:,2]),m['all_px'],atol=1.e-4)
 assert np.allclose(a[:,2]*16,np.round(a[:,2]*16))
 return m,a.T,fb
def describe(zfile,name):
 meta,a,fb=read(zfile,name)
 x,y,d,g,support,spread,lx,ly,ok,k,dt=a
 stable=(support>=5)&(spread<1.10)
 strict=stable&(ok>0)
 print(meta['name'],a.shape,meta['frames'],np.unique(k).size,fb)
 results=[]
 for label,w in [('all',x>=0),('stable',stable),('strict',strict),('near_sync',stable&(abs(dt)<.01)),('near',stable&(g>=8)),('mid',stable&(g>=4)&(g<8)),('far',stable&(g<4)),('center',stable&(abs(x-320)<100)),('edges',stable&(abs(x-320)>200)),('left',stable&(x<250)),('right',stable&(x>430)),('top',stable&(y<160)),('bottom',stable&(y>240))]:
  if not w.any():continue
  t=g[w]-d[w];v=w&(ok>0)
  row=dict(ds=meta['name'],group=label,n=len(t),p25=np.quantile(t,.25),median=np.median(t),p75=np.quantile(t,.75),abs_raw=np.median(abs(t)),abs_fixed=np.median(abs(t-1.5)),depth_rel_raw=np.median(abs(g[w]/d[w]-1)),depth_rel_fixed=np.median(abs(g[w]/(d[w]+1.5)-1)),lk=np.median(g[v]-lx[v]),vertical=np.median(ly[v]))
  print(label,len(t),*(round(float(e),3) for e in list(row.values())[3:]))
  results.append(row)
 return results
if __name__=='__main__':
 rows=[]
 for t in sys.argv[1:]:rows+=describe(*t.split(':'))
 with open('lidar_stats.csv','w') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
