from pathlib import Path
p=Path('threshold/score.py')
s=p.read_text().replace("('e1','e2')","('e1','e2','e3')").replace("""        for key in ['shared','permu8','permB8','power4','power16','gate90','gate95','gate99','sharedpixel']:
            t,x=scores['m3ed',key]
            t2,y=scores['m3ed','power8']
            np.testing.assert_array_equal(t,t2)
            contrasts.append(dict(ds='m3ed',src=key,**blocks(t,x-y)))""","""        for candidate in ('power8','gate90'):
            for key in ['shared','permu8','permB8','gateA90','gateB90','power4','power16','power8','gate90','gate95','gate99','sharedpixel']:
                if key==candidate:continue
                t,x=scores['m3ed',key]
                t2,y=scores['m3ed',candidate]
                np.testing.assert_array_equal(t,t2)
                contrasts.append(dict(ds='m3ed',src=key,candidate=candidate,**blocks(t,x-y)))""").replace("            table.append(dict(ds=ds","            c=rec[ds,'gate90']\n            table.append(dict(ds=ds,gate90=c['ape_m'],gate90_step_mm=c['length_mm'],gate90_fps=c['fps'],endpoint_gate90=c['end_ape_m']")
p.write_text(s)
