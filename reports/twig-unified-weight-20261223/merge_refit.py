from summary import *
replacement={(r['route'],r['model']):r for r in read('refit')}
assert len(replacement)==33
for tag in ['results','adaptive','expanded']:
    ls=[replacement.get((r['route'],r['model']),r) for r in read(tag)]
    save(tag,ls)
    for name in ['garden','park','rosario']:
        save(f'ct/{name}-{tag}',[r for r in ls if r['route']==name])
