from signed import *
from summarize import read,splits

def depth_test(n):
    a,m,*_=setup(n)
    ok,u,c,v=features(a)
    y,r=truth(n,a,'slerp')
    direction=truth(n,a,'slerp',axis=True)
    s,j=a['s'],a['t'];T=a['T'];K=a['K'];g=a['gt'];clock=a['time']
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(clock)
    gt=np.column_stack([np.interp(clock,g[:,0],v)for v in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(s))]
    x=(cam[j].inv()*cam[s]).apply(ray)
    trans=cam[j].inv().apply(gt[s]-gt[j])
    def proj(rho):
        X=x+trans*rho[:,None]
        return X[:,:2]/np.maximum(.1,X[:,2:])*np.diag(K)[:2]+K[:2,2]
    q=m&ok&np.isfinite(y)&(x[:,2]+trans[:,2]*a['rho']>.1)
    gap=dot(a['target']-a['depth'][:,:2],u)*dot(u,direction)
    # local gap projected onto the true axis = KLT error - disparity term - remaining term
    depth=dot(proj(a['rho'])-proj(r),direction)
    pose=dot(a['depth'][:,:2]-proj(a['rho']),direction)
    np.testing.assert_allclose((y-depth-pose)[q],dot(a['target']-a['depth'][:,:2],direction)[q],atol=1.e-7)
    b,d=json.loads(Path('signed.json').read_text())[n]
    change=expit(d[0]+d[1]*np.log1p(abs(c)))*gap
    corr=lambda e:spearmanr(gap[q],e[q]).statistic
    med=lambda e:np.median(abs(e[q]))
    return dict(route=n,N=q.sum(),corr_track=corr(y),corr_neg_stereo=corr(-depth),corr_neg_pose=corr(-pose),med_track=med(y),med_stereo=med(depth),med_pose=med(pose),med_corrected=med(y-change),med_gap=med(gap))
def main():
    os.chdir(ROOT/'first')
    stats=[depth_test(n) for n in names]
    os.chdir(ROOT)
    save('decomposition',stats)
    out=[]
    for s in splits:
        records=read(s+'/out')+read(s+'/shifts')
        for n in names:
            r={x['method']:x for x in records if x['route']==n}
            for k in ('relative','full','partial','conditional'):
                change=lambda field:100*(float(r[k][field])/float(r['base'][field])-1)
                out.append(dict(route=n,split=s,method=k,ape_change=change('ape'),sim3_change=change('sim3'),base_rescale=r['base']['rescale'],new_rescale=r[k]['rescale']))
    save('scale',out)
if __name__=='__main__':main()
