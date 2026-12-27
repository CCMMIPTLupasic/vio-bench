from pathlib import Path
p=Path('analyze.py');s=p.read_text()
a=s.index("                    summary=info")
b=s.index("                    datasets.append",a)
s=s[:a]+'''                    if mode.startswith('shared'):
                        summary=info['summary']['shared']
                        assert summary['steps']>0 and summary['secondary']['emitted']==len(p)
                        record['dual_ba']=summary['steps']
                    else:
                        summary=info['summary']['conditional']
                        assert summary['outputs']==len(p) and summary['steps']>0
                        record.update(summary)
'''+s[b:]
a=s.index("                if mode!='diagnostic':")
b=s.index('                with np.load(io.BytesIO',a)
s=s[:a]+'''                if mode.startswith('shared'):
                    from tools.track_influence.conditional import combine
                    a,b=[np.loadtxt(io.BytesIO(z.read(folder+part+'.txt'))) for part in ('groups','pooled')]
                    for v in (a,b):
                        np.testing.assert_array_equal(p[:,[0,8]],v[:,[0,8]])
                    np.testing.assert_allclose(combine(a[:,:8],b[:,:8],"body"),p[:,:8],atol=2e-8,rtol=0)
                    score(mode+'-a',a)
                    score(mode+'-b',b)
                if mode not in ('diagnostic','placebo'):
                    score(mode,p)
                    continue
                score('base' if mode=='diagnostic' else 'placebo-base',p)
'''+s[b:]
s=s.replace('                    for name in sorted(f.files):','''                    from rolling import stream_offsets
                    trigger=p[:,8].astype(int)
                    frames=np.arange(trigger[-1]-len(p)+1,trigger[-1]+1)
                    for name in sorted(f.files):
                        if '-delay' not in name:
                            stack=np.stack([f[name+suffix] for suffix in ('','-delay2','-delay4','-delay6')])
                            x=p.copy()
                            x[:,1:4]+=stream_offsets(stack,trigger,frames,tail=False)
                            score('local-'+name,x)
''')
s=s.replace('    for ds in sorted(set(datasets)):', '    for ds in sorted(set(datasets)):').replace("'groups','full','base','unit-fixed','pixel-fixed','pooled-fixed','unit-schur','pixel-schur','pooled-schur'","'full','base','local-unit-schur','local-pooled-schur','bounded','shared','local-own'")
p.write_text(s)
