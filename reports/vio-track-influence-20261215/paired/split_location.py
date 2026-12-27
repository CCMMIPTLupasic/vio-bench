import zipfile,json
with zipfile.ZipFile("jobs.zip") as src,zipfile.ZipFile("places.zip","w",zipfile.ZIP_DEFLATED) as out:
 for f in src.namelist():
  body=src.read(f)
  if f=='jobs.json':body=json.dumps([['winter','graph'],['winter','post']]).encode()
  if f=='hook.py':
   s=body.decode().replace("'ct3','l2'", "'ct3','l2','post','graph'").replace("groups=mode in ('full','groups')","groups=mode in ('full','groups','graph')").replace('    if not groups:\n        native_translation.',"    if mode=='graph':\n        native_translation.").replace("if mode not in ('full','spread'):","if mode not in ('full','spread','graph','post'):")
   compile(s,f,'exec')
   body=s.encode()
  out.writestr(f,body)
