<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grass01 и Grass02 · M3DGR</title>
<style>
*{box-sizing:border-box}body{max-width:1060px;margin:auto;padding:20px;color:#143448;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}header,nav,.legend,.bar,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,footer,.bar{justify-content:space-between}h1{font-size:clamp(20px,3vw,30px);margin:0}button{font:inherit;border:1px solid #c1d5db;border-radius:8px;color:#16354b;background:white;padding:7px 14px;cursor:pointer}button.active{background:#16354b;color:white}button:hover{border-color:#088577}button:disabled{opacity:.35}main{display:grid;grid-template-columns:1.55fr 1fr;gap:22px;margin-top:14px}img{width:100%;display:block;aspect-ratio:4/3;object-fit:contain;background:#f4f7f8;border-radius:8px}article{display:flex;flex-direction:column;justify-content:space-between}svg{display:block;width:100%;overflow:visible}#map{height:100%;min-height:290px;max-height:430px}#chart{height:146px;cursor:crosshair}#slider{accent-color:#087d75;flex:1;min-width:80px}p,small,footer{color:#506877;font-size:14px;margin:9px 0}.bar{margin-top:10px}.legend{margin:12px 0 2px;gap:8px 18px;font-size:15px}.legend strong{margin-right:auto}.b{color:#b2551e}.c{color:#087d75}svg text{font:12px system-ui;fill:#536c7d}circle[data-i]{cursor:pointer}.small{font-size:13px}#shot{font-size:15px}#mapTitle{font-size:14px;text-align:center}#local{font-size:14px;line-height:1.6}#local b{display:inline-block;margin-right:12px}summary{cursor:pointer}details{font-size:14px;margin:10px 0}#route{color:#37566a}#strip{display:flex;gap:3px;margin-top:10px}#strip button{padding:1px;border:2px solid transparent;border-radius:5px;flex:1;min-width:0}#strip button.on{border-color:#087d75}#strip img{border-radius:3px}button:focus-visible{outline:2px solid #078573}@media(max-width:680px){main{grid-template-columns:1fr}#map{height:310px}#strip{display:grid;grid-template-columns:repeat(9,1fr)}.legend strong{flex-basis:100%}body{padding:13px}header{gap:7px}article{gap:6px}#local{text-align:center}}
</style>
<header><h1>M3DGR · Поездки по парку</h1><nav><button id="a">Grass01</button><button id="b">Grass02</button></nav></header>
<p id="route"></p>
<main><section><img id="frame" alt="Изображение с камеры робота"><div class="bar"><strong id="shot"></strong><small id="counter"></small></div>
<div class="bar"><button id="prev" aria-label="Предыдущий кадр">←</button><input id="slider" type="range" min="0" max="26" step="1" aria-label="Выбрать снимок"><button id="next" aria-label="Следующий кадр">→</button></div></section>
<article><strong id="mapTitle">Вид сверху · эталонная траектория</strong><svg id="map" aria-label="Положение робота на маршруте"></svg><div id="local"></div></article></main>
<div id="strip"></div>
<div class="legend"><strong>Ошибка положения, м</strong><b class="b" id="old"></b><b class="c" id="fresh"></b></div>
<svg id="chart" aria-label="Ошибка положения во времени"></svg>
<p id="warn"></p><footer>Выберите снимок на маршруте, на графике или стрелками ← →.</footer>
<details><summary>Как читать график</summary><p>На карте тёмная линия показывает эталонный путь. Оранжевая и зелёная линии показывают оценки TWIG. Turn-check — исходная версия, Continuity добавляет оценку скорости, наклона и плавности масштаба. Под картой указано расстояние в 3D до эталона в ближайший к снимку момент измерения. В легенде — среднеквадратичная ошибка за весь заезд (APE).</p><p>Каждую траекторию совместили с эталоном поворотом и переносом без изменения масштаба. График построен по всем сопоставленным позам. Снимки выбраны из входного потока TWIG, номера кадров начинаются с нуля. Время указано от начала прогона. Изображения выводятся без интерполяции.</p></details>
<script>
const data=##DATA##;
const $=id=>document.getElementById(id),fmt=(x,n=2)=>x.toFixed(n).replace('.',','),time=x=>[Math.floor(Math.round(x)/60),Math.round(x)%60].map(i=>String(i).padStart(2,'0')).join(':'),col=['#16354b','#bc622e','#098377'];
let d,pos=0;
function line(x,y,a,b,c='#dfe8ed',w=1){return '<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+c+'" stroke-width="'+w+'"/>'}
function label(x,y,t,align='start'){return '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'">'+t+'</text>'}
function trace(X,Y,c,w){return '<polyline fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" points="'+d.rows.map(r=>X(r).toFixed(2)+','+Y(r).toFixed(2)).join(' ')+'"/>'}
function dot(x,y,c,r,tag=''){return '<circle cx="'+x+'" cy="'+y+'" fill="'+c+'" stroke="white" stroke-width="1.5" r="'+r+'" '+tag+'/>'}
function draw(){
 const map=$('map'),W=map.clientWidth,H=map.clientHeight,row=d.rows[d.photos[pos][2]];
 const xs=d.rows.flatMap(r=>[r[1],r[3],r[6]]),ys=d.rows.flatMap(r=>[r[2],r[4],r[7]]);
 const scale=Math.min((W-48)/(Math.max(...xs)-Math.min(...xs)),(H-58)/(Math.max(...ys)-Math.min(...ys)));
 const cx=(Math.max(...xs)+Math.min(...xs))/2,cy=(Math.max(...ys)+Math.min(...ys))/2;
 const X=x=>W/2+(x-cx)*scale,Y=y=>H/2-(y-cy)*scale;
 const step=d.sec>200?20:10;
 let m=line(10,H-13,10+scale*step,H-13,col[0],2)+label(16+scale*step,H-9,step+' м');
 [3,6,1].forEach((a,i)=>{m+=trace(r=>X(r[a]),r=>Y(r[a+1]),col[(i+1)%3],i===2?2:1.6)});
 d.photos.forEach((f,i)=>{let r=d.rows[f[2]];m+=dot(X(r[1]),Y(r[2]),col[0],4.6,'data-i="'+i+'"')});
 m+=dot(X(row[3]),Y(row[4]),col[1],6)+dot(X(row[6]),Y(row[7]),col[2],6)+dot(X(row[1]),Y(row[2]),col[0],8);
 map.innerHTML=m;
 let w=$('chart').clientWidth,h=116,top=Math.ceil(Math.max(...d.rows.map(r=>Math.max(r[5],r[8])))*2)/2,tx=t=>32+t/d.sec*(w-58),ey=e=>h-e*(h-9)/top;
 const [start,end]=d.sec>200?[203,217]:[109.43,115.43];let out='<rect x="'+tx(start)+'" y="8" width="'+(tx(end)-tx(start))+'" height="108" fill="#f8eaca"/>';
 for(let i=0;i<3;i++){let e=top*i/2,y=ey(e);out+=line(32,y,w-12,y)+label(26,y+4,fmt(e,2).replace(/,?0+$/,'')||'0','end')}
 for(let s=0;s<=d.sec;s+=(w>650?30:60)){if(tx(s)<w-18)out+=label(tx(s),139,time(s),'middle')}
 out+=trace(r=>tx(r[0]),r=>ey(r[5]),col[1],1.6)+trace(r=>tx(r[0]),r=>ey(r[8]),col[2],1.8);
 out+=line(tx(row[0]),5,tx(row[0]),h,col[0],1.3)+dot(tx(row[0]),ey(row[5]),col[1],5)+dot(tx(row[0]),ey(row[8]),col[2],5);
 $('chart').innerHTML=out;
}
function show(i){
 pos=Math.max(0,Math.min(d.photos.length-1,i));const [idx,t,j,img]=d.photos[pos],r=d.rows[j];
 $('frame').src='data:image/jpeg;base64,'+img;$('slider').value=pos;$('prev').disabled=!pos;$('next').disabled=pos===d.photos.length-1;
 $('shot').textContent=time(t)+'  ·  кадр '+idx;$('counter').textContent=(pos+1)+' из '+d.photos.length;
 $('local').innerHTML='Ошибка в '+time(r[0])+' <span class="small">(разница с фото '+Math.round(Math.abs(r[0]-t)*1000)+' мс)</span><br><b class="b">Turn-check '+fmt(r[5])+' м</b><b class="c">Continuity '+fmt(r[8])+' м</b>';
 Array.from($('strip').children).forEach((b,k)=>b.classList.toggle('on',k===pos));draw()
}
function load(i){
 d=data[i];$('slider').max=d.photos.length-1;$('warn').textContent=i?'01:49–01:55 · В эталоне высота резко падает и возвращается на прежний уровень. Перепад около 2 м.':'03:23–03:37 · Во время разворота в эталоне записана прямая с постоянной скоростью. Участок похож на интерполяцию.';$('a').classList.toggle('active',i===0);$('b').classList.toggle('active',i===1);
 $('route').textContent=(i?'Петля у водоёма с возвращением к старту':'Дорожки и газон с разворотом в конце')+'   ·   '+time(d.sec)+'   ·   '+d.count+' кадров RGB-D   ·   '+d.rows.length+' поз с эталоном';
 $('old').textContent='Turn-check · APE '+fmt(d.ape[0],3)+' м';$('fresh').textContent='Continuity · APE '+fmt(d.ape[1],3)+' м';
 $('strip').innerHTML=d.photos.map((f,k)=>'<button data-i="'+k+'" title="'+time(f[1])+'"><img alt="Кадр '+f[0]+'" src="data:image/jpeg;base64,'+f[3]+'"></button>').join('');
 show(0)
}
$('slider').oninput=e=>show(+e.target.value);$('a').onclick=()=>load(0);$('b').onclick=()=>load(1);$('prev').onclick=()=>show(pos-1);$('next').onclick=()=>show(pos+1);
$('map').onclick=$('strip').onclick=e=>{let b=e.target.closest('[data-i]');if(b)show(+b.dataset.i)};
$('chart').onclick=e=>{let t=(e.clientX-$('chart').getBoundingClientRect().left-32)*d.sec/($('chart').clientWidth-58);let a=d.photos.map(f=>Math.abs(f[1]-t));show(a.indexOf(Math.min(...a)))};
window.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(pos+(e.key==='ArrowRight'?1:-1))}};window.onresize=draw;load(0);
</script></html>
