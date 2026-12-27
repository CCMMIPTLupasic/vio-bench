from pathlib import Path
src=Path('TWIG-explore.html').read_text()
test="""
<script>
const issues=[];window.addEventListener('error',e=>issues.push(e.message));window.addEventListener('unhandledrejection',e=>issues.push(String(e.reason)));
async function smoke(){
for(let m=0;m<4;m++){
 change(m);
 for(let o of Array.from(el('route').options)){
  el('route').value=o.value;select();
  for(let opt of Array.from(el('option').options)){
    el('option').value=opt.value;load();
    if(m<2){peak();el('zoom').click();if(!plots.time.length)throw Error('empty')}
    else{await Promise.all(imgs.map(i=>i.decode()));pics();if(!el('info').textContent)throw Error('no points')}
  }
 }
}
change(0);el('route').value='mh05';select();txt('crosscheck','PASSED '+issues.join(' '));
}
smoke().catch(e=>{txt('crosscheck',String(e))})
</script>
"""
Path('smoke.html').write_text(src.replace('<header>', '<div id="crosscheck">TESTING</div><header>').replace('</html>',test+'</html>'))
