from pathlib import Path
src=Path('depth_ape.py').read_text()
src=src.replace("    for mode in ('base','avg5','patch','both','spread'):","""    wide=np.load('apecache/'+n+'-wide.npz')['extra'].astype(float)
    np.testing.assert_allclose(wide[:,1],extra[:,0],rtol=.00002,atol=.00005)
    for mode in ('base','avg2','avg10','avg20'):""").replace("if mode=='avg5':val[:,6]=extra[:,0]/a['fb']","if mode!='base':val[:,6]=wide[:,[2,5,10,20].index(int(mode[3:]))]/a['fb']").replace("if mode in ('base','avg5'):return weights","return weights").replace("'matched/","'sweep/").replace("if Path('apecache/'+n+'.npz').exists():break","if Path('apecache/'+n+'-wide.npz').exists() and Path('apecache/'+n+'.npz').exists():break").replace("save('ape',out)","save('radii',out)")
Path('sweep').mkdir(exist_ok=True)
exec(compile(src,'depth_ape.py','exec'))
