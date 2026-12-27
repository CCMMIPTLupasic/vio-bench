from measure import *
for n in CAL+ALL+EXTRA[-2:]:
    f='signals/'+n+'.npz';z=dict(np.load(f))
    if n in EXTRA:z['pre_diff']=z['diff']
    else:
        w=Replay(n,[421]);P=R.from_quat(w.ref['pre'][:,4:]);B=R.from_quat(w.b[:,4:])
        g=R.from_rotvec(np.nan_to_num(w.raw))
        z['pre_diff']=angle(P[:-1]*g*P[1:].inv(),P[:-1].apply(B[:-1].inv().apply(z['u'])))
    np.savez_compressed(f,**z)
