<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TWIG-VIO · Как выбираются опоры</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:21px 24px;color:#183748;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}h1{font-size:clamp(23px,3vw,31px);margin:7px 0 0}h2{font-size:18px;margin:6px 0}b{color:#087568}header,nav,.line{display:flex;align-items:center;gap:8px;flex-wrap:wrap}header{justify-content:space-between;font-size:14px;letter-spacing:.04em}p{margin:8px 0 15px;color:#476275}button{padding:7px 13px;border:1px solid #cad9df;border-radius:8px;color:#183748;background:white;font:inherit;cursor:pointer}button.active{background:#16394b;color:white;border-color:#16394b}button:hover{border-color:#098779}.pair,.cols{display:grid;grid-template-columns:1fr 1fr;gap:19px;margin:14px 0}svg{width:100%;display:block;aspect-ratio:1.6;border-radius:7px;background:#1f303c;cursor:crosshair}figure{margin:0}figcaption{font-size:14px;margin:4px 0 0;color:#415c70}.bar{display:grid;grid-template-columns:1fr auto;gap:4px 12px;margin:9px 0;align-items:center}.bar div{height:6px;background:#dae6ec;border-radius:4px;grid-column:span 2}.bar i{display:block;height:6px;background:#15877c;border-radius:4px}small{color:#53697c;font-size:14px}.note{font-size:15px;border-top:1px solid #dfe6ea;padding-top:10px}.cols>div{padding:13px 20px 11px;background:#f0f6f7;border-radius:11px}#why{font-size:15px}#chosen{margin-top:16px}#why.bad{color:#995020}#why.good{color:#097066}#only{accent-color:#087568}label{cursor:pointer}summary{cursor:pointer;font-weight:600}details{margin-top:16px}button:focus-visible{outline:2px solid teal}#all{margin-left:auto}#num{min-width:100px;text-align:center}@media(max-width:740px){body{padding:14px}.pair,.cols{grid-template-columns:1fr;gap:10px}#all{margin-left:0}button{font-size:14px;padding:7px 10px}nav{gap:6px}header{font-size:12px}}
</style>
<header><b>TWIG-VIO  /  OBSERVER</b><span>M3ED  ·  Tree Tunnel  ·  34,08–34,32 с</span></header>
<h1>Почему одни точки влияют на длину шага, а другие отсеиваются</h1>
<p>Выберите точку на снимке. Слева отмечено её исходное положение, справа — куда её перенёс трекер KLT.</p>
<nav id="tabs"><button>A → B</button><button>B → A</button><button>B → C</button><button>C → B</button><span id="count"></span><label id="all"><input type="checkbox" id="only"> Показывать только отобранные</label></nav>
<section class="pair"><figure><svg id="left" viewBox="0 0 640 400" aria-label="Исходный кадр"></svg><figcaption id="lc"></figcaption></figure><figure><svg id="right" viewBox="0 0 640 400" aria-label="Соседний кадр"></svg><figcaption id="rc"></figcaption></figure></section>
<div class="line"><button id="prev" aria-label="Предыдущая точка">←</button><span id="num"></span><button id="next" aria-label="Следующая точка">→</button><button id="good">Пример отбора</button><button id="bad">Пример отсева</button><small>Бирюзовые точки прошли отбор, серые выбыли. Кольцо отмечает выбранную пару.</small></div>
<section class="cols"><div><h2 id="decision"></h2><div id="metrics"></div><p id="why"></p></div><div><h2>Все четыре направления вместе</h2><div id="summary"></div><p id="result"></p></div></section>
<div class="note"><b>Что происходит со спорной точкой?</b> Если она проходит пороги, но плохо согласуется с движением остальных, решатель уменьшает её вес. Каждая точка предлагает свой коэффициент. Общее решение учитывает повороты и гироскоп.</div>
<details><summary>Как проверить по коду</summary><p>Запустите <code>python walkthrough.py</code> из распакованного архива. В <code>packet_scale.py</code> функция <code>measure</code> вычисляет параллакс и ошибку поперёк ожидаемого смещения. В <code>joint_packet.py</code> функция <code>_support</code> отбирает опоры, а <code>_solve</code> уточняет два поворота, смещение гироскопа и множитель длины.</p><p>На рисунках реальные данные после проверки трекинга туда и обратно. Цифры относятся к трём позам до окна скорости. Включение фильтра на странице меняет только видимость точек. Шаг 2,001 м — оценка алгоритма, без сравнения с эталоном.</p></details>
<script>
const data=@@ROWS@@,imgs=@@IMGS@@,directions=[[0,1],[1,0],[1,2],[2,1]],times=['A · 34,08 с','B · 34,20 с','C · 34,32 с'],fmt=(x,n=2)=>x.toFixed(n).replace('.',','),el=id=>document.getElementById(id);
let dir=0,rows=[],pos=0;
function svg(id,t,cx,cy){
 let out='<image x="0" y="0" width="640" height="400" href="data:image/png;base64,'+imgs[t]+'"/>';
 function marker(r,radius,color,stroke,w){return '<circle cx="'+r[cx]+'" cy="'+r[cy]+'" r="'+radius+'" fill="'+color+'" stroke="'+stroke+'" stroke-width="'+w+'"/>'}
 for(const r of rows)out+=marker(r,r.keep?4:3,r.keep?'#33ffce':'#c3cad0','#112836',1);
 const r=rows[pos];out+=marker(r,11,'none','#152738',5)+marker(r,11,'none','#ffe55a',3)+marker(r,4,'#ffe55a','#091826',1.3);
 const e=el(id);e.innerHTML=out;
 e.onclick=event=>{let b=e.getBoundingClientRect(),x=(event.clientX-b.left)/b.width*640,y=(event.clientY-b.top)/b.height*400;const d=rows.map(a=>Math.hypot(a[cx]-x,a[cy]-y));show(d.indexOf(Math.min(...d)))};
}
function show(idx){
 pos=(idx+rows.length)%rows.length;let r=rows[pos];svg('left',r.i,'x','y');svg('right',r.j,'u','v');
 el('lc').textContent=times[r.i]+'   ·   ('+fmt(r.x,1)+' / '+fmt(r.y,1)+') пикс.';el('rc').textContent=times[r.j]+'   ·   ('+fmt(r.u,1)+' / '+fmt(r.v,1)+') пикс.';
 el('num').textContent=(pos+1)+' из '+rows.length;
 el('decision').textContent=r.keep?'Опора участвует в решении':'Соответствие отброшено';
 el('metrics').innerHTML=[['Глубина в исходном кадре',fmt(r.z)+' м'],['Параллакс',fmt(r.par)+' пикс.'],['Поперечная ошибка',fmt(r.epi,3)+' пикс.'],['Коэффициент от одной точки',fmt(r.ratio,3)]].map(([k,v])=>'<div class="line" style="justify-content:space-between">'+k+'<strong>'+v+'</strong></div>').join('');
 el('why').className=r.keep?'good':'bad';el('why').textContent=r.keep?'Все пороги пройдены. Вклад зависит ещё и от ошибки проекции.':r.why.join(' · ')+'.';
}
function select(k){
 dir=k;let [i,j]=directions[k];Array.from(el('tabs').querySelectorAll('button')).forEach((b,l)=>b.className=l===k?'active':'');
 const all=data.filter(r=>r.i===i&&r.j===j);el('count').textContent='Отобрано '+all.filter(r=>r.keep).length+' из '+all.length;
 rows=all.filter(r=>!el('only').checked||r.keep);show(rows.findIndex(r=>r.keep));
}
el('summary').innerHTML=[['После обратной проверки',data.length],['После проверки геометрии',data.filter(r=>r.first).length],['После повышения порога параллакса',data.filter(r=>r.keep).length]].map(([k,n])=>'<div class="bar">'+k+'<strong>'+n+'</strong><div><i style="width:'+100*n/data.length+'%"></i></div></div>').join('');
el('result').innerHTML='Коэффициент после уточнения <b>1,04971</b>. Два шага вместе изменились с 1,906 до <b>2,001 м</b>.';
el('good').onclick=()=>show(rows.findIndex(r=>r.keep));el('bad').onclick=()=>{el('only').checked=false;select(dir);show(rows.findIndex(r=>!r.keep))};el('only').onchange=()=>select(dir);
el('prev').onclick=()=>show(pos-1);el('next').onclick=()=>show(pos+1);Array.from(el('tabs').querySelectorAll('button')).forEach((b,k)=>b.onclick=()=>select(k));window.onkeydown=e=>{if(e.key==='ArrowRight')show(pos+1);if(e.key==='ArrowLeft')show(pos-1)};select(0);
</script></html>
