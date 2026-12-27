<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TWIG · Скорость и ошибки</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;padding:2rem;margin:auto;color:#142d42;font:16px/1.45 -apple-system,system-ui,Arial,sans-serif}
h1{font-size:clamp(28px,4vw,40px);margin:7px 0 18px;line-height:1.15}h2{font-size:18px;margin:10px 0}label{font-size:14px;color:#496479}select{font:inherit;font-size:16px;display:block;margin:4px 0 0;padding:9px 26px 9px 10px;color:#142d42;border:1px solid #cfdae2;border-radius:6px;max-width:100%;background:white}
.top{display:flex;flex-wrap:wrap;gap:14px}.stats{display:grid;grid-template-columns:repeat(5,1fr);margin:25px 0 16px;padding:16px 0;border:solid #d2e0e6;border-width:1px 0;gap:10px}.stats div{font-size:13px;color:#496479}.stats strong{font-size:25px;display:block;color:#007565}
p,details{color:#496479;font-size:15px}summary{cursor:pointer;color:#166459;font-weight:600}b{color:#007565}canvas{width:100%;display:block;height:360px}.small{height:142px}
#caption{margin-bottom:1px}#hover{font-size:15px;color:#a0441e;min-height:1.5em}section{display:grid;grid-template-columns:1.45fr 1fr;gap:25px}article{min-width:0}footer{margin-top:24px;padding-top:12px;border-top:1px solid #cfdae2}a{color:#3862aa}
@media(max-width:800px){section{display:block}.stats{grid-template-columns:repeat(2,1fr)}body{padding:1rem}canvas{height:300px}select{max-width:90vw}}
</style>
<b>TWIG-VIO　/　АНАЛИЗ ОШИБОК</b><h1>Как скорость связана с ошибкой</h1>
<div class="top">
<label>Маршрут<select id="route"></select></label><label>Измерение<select id="kind"></select></label>
<label>Вид<select id="view"><option value="abs">По модулю</option><option value="signed">Со знаком</option></select></label>
<label>Разбиение для графиков<select id="scheme"><option value="width">Равные интервалы</option><option value="quantile">Равное число точек</option></select></label>
</div><div class="stats" id="stats"></div>
<p id="caption"></p>
<section><article><h2 id="ylab"></h2><canvas id="cloud"></canvas></article><article><h2>Сколько наблюдений в диапазоне</h2><canvas id="bars" class="small"></canvas><h2>Средняя ошибка по диапазонам</h2><canvas id="av" class="small"></canvas></article></section>
<div id="hover"></div>
<p id="summary"></p><details><summary>Как читать показатели</summary>
<p>ρ Спирмена измеряет монотонную связь. r Пирсона измеряет линейную. Для r с равными весами каждому непустому из восьми равных по ширине диапазонов дан одинаковый суммарный вес. Переключатель разбиения меняет только рисунки. Оценка по редким скоростям менее устойчива.</p>
<p>Взаимная информация вычислена по квартилям обеих переменных. Вычтен средний результат 999 случайных перестановок временных блоков длиной 5 с. Отрицательная разность соответствует уровню случайных колебаний. q — поправка Бенджамини и Хохберга для 184 проверок. Этот тест чувствителен к общим трендам во времени. Он не устанавливает причину связи.</p>
<p>Скользящие окна перекрываются. Для ρ приведён ориентировочный 95% интервал, полученный повторной выборкой блоков по 5 с. Правые графики показывают число наблюдений и среднее в каждом диапазоне. Полоса на облаке покрывает интервал от 10-го до 90-го процентиля.</p>
</details><footer><a href="TWIG-dependencies.pdf">PDF с разбором</a>　<a href="clouds.csv">Все коэффициенты</a>　<a href="bins.csv">Данные диапазонов</a></footer>
<script>
const M=__MODEL__,E=id=>document.getElementById(id),R=E('route'),K=E('kind'),V=E('view'),S=E('scheme'),F=(v,d=3)=>(+v).toFixed(d).replace('.',',').replace('-','−');
const keys={v5:'Скорость · 0,5 с',v10:'Скорость · 1 с',v20:'Скорость · 2 с',gap:'Гироскоп и PnP',short:'Гироскоп · 0,1 с',long:'Гироскоп · 1 с'};
for(let k of ['short','long']){keys[k+'bias']=keys[k]+' с поправкой';for(let j of [k,k+'bias'])keys[j+'_speed']=keys[j]+' × скорость'}
for(let [n,s] of Object.entries(M.names))R.add(new Option(s,n));
let loc=[];
function route(){let old=K.value;K.innerHTML='';for(let k in M.data[R.value])K.add(new Option(keys[k],k));K.value=(old in M.data[R.value])?old:('v10'in M.data[R.value]?'v10':'short');draw()}
function draw(){
 const n=R.value,k=K.value,abs=V.value==='abs',v=k.startsWith('v'),gap=k==='gap',linear=v||k.endsWith('_speed'),unit=v?'м/с':'°/с',xu=linear?'м/с':'°/с',a=abs?Math.abs:z=>z;
 let match=r=>r.route===n&&r.kind===k&&r.view===V.value,r=M.stats.find(match),g=M.bins.filter(w=>match(w)&&w.scheme===S.value),z=M.data[n][k].map(d=>[a(d[0]),a(d[1]),d[2]]);
 E('stats').innerHTML=[['ρ Спирмена',F(r.rho)],['r Пирсона',F(r.pearson)],['r с равными весами',F(r.balanced)],['Информация сверх фона',F(r.excess)+' бит'],['q после поправки',F(r.q)]].map(d=>'<div>'+d[0]+'<strong>'+d[1]+'</strong></div>').join('');
 E('ylab').textContent=(abs?'Модуль ошибки':'Ошибка')+(gap?' между IMU и PnP':'')+', '+unit;
 let xlab=(gap?'Угловая скорость IMU':linear?'Эталонная скорость':'Эталонная угловая скорость')+', '+xu;
 E('caption').textContent=r.N+' наблюдений. Интервал для ρ от '+F(r.lo)+' до '+F(r.hi)+'. Исходная взаимная информация '+F(r.bits)+' бит, фон '+F(r.null)+' бит.';
 E('summary').textContent=gap?'Сравниваем два измерения. В расхождение могут вносить вклад оба метода.':v?(['spot_easy','spot_hard','easy2','plaza','road1'].includes(n)?'Отдельная ветка KLT с синхронизацией. ':'Основная ветка TWIG. ')+'Скорость равна расстоянию между концами окна, делённому на его длину. Ошибка со знаком равна оценке минус эталон.':'Сравниваем проекцию расхождения поворотов на вертикаль, делённую на длину интервала.'+(k.includes('bias')?' Вычтено смещение из эталонного файла EuRoC.':' Гироскоп без вычитания смещения.');
 E('hover').textContent='Наведите курсор на точку, чтобы увидеть время измерения.';
 function plot(id){
 let c=E(id),d=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*d;c.height=h*d;let p=c.getContext('2d');p.scale(d,d);
 let l=58,t=12,b=h-43,rgt=w-15,on=id==='cloud',bars=id==='bars',xx=z.map(d=>d[0]),ys=on?z.map(d=>d[1]):g.map(d=>+d[bars?'n':'mean']),xmin=Math.min(...xx),xmax=Math.max(...xx),ymin=Math.min(0,...ys),ymax=Math.max(0,...ys),pad=(ymax-ymin)*.06;ymax+=pad;if(ymin<0)ymin-=pad;
 const X=x=>l+(x-xmin)/(xmax-xmin)*(rgt-l),Y=y=>b-(y-ymin)/(ymax-ymin)*(b-t),mid=q=>S.value==='width'?X((+q.left+ +q.right)/2):l+(+q.i+.5)*(rgt-l)/8;
 let line=(x,y,j,k,col,lw=1)=>{p.strokeStyle=col;p.lineWidth=lw;p.beginPath();p.moveTo(x,y);p.lineTo(j,k);p.stroke()};
 p.font='12px Arial';p.textAlign='right';p.fillStyle='#496479';
 for(let i=0;i<=(on?5:3);i++){let val=ymin+(ymax-ymin)*i/(on?5:3);line(l,Y(val),rgt,Y(val),'#e1e9ed');p.fillText(F(val,bars?0:ymax-ymin>4?1:ymax-ymin<.12?3:2),l-7,Y(val)+4)}
 line(l,Y(0),rgt,Y(0),'#8296a8');p.textAlign='center';
 if(!on&&S.value==='quantile'){for(let i=0;i<8;i++)p.fillText('Q'+(i+1),l+(i+.5)*(rgt-l)/8,b+17)}
 else for(let i=0;i<=4;i++){let x=xmin+(xmax-xmin)*i/4;p.fillText(F(x,xmax-xmin>10?0:1),Math.min(w-18,X(x)),b+17)}
 p.fillText(!on&&S.value==='quantile'?'Группы от меньшей скорости к большей':xlab,(l+rgt)/2,h-4);
 if(on){
 loc=[];p.fillStyle='#00756552';for(let [x,y,tm]of z){p.beginPath();p.arc(X(x),Y(y),2.1,0,Math.PI*2);p.fill();loc.push([X(x),Y(y),x,y,tm])}
 for(let q of g){let x=X(+q.x);line(x,Y(q.p10),x,Y(q.p90),'#bb471f90',3);p.fillStyle='#bb471f';p.beginPath();p.arc(x,Y(q.mean),3.6,0,Math.PI*2);p.fill()}
 }else{
 for(let q of g){let x=mid(q),val=+q[bars?'n':'mean'],ww=(rgt-l)*.088;p.fillStyle=bars?'#3862aa':'#b34c24';p.fillRect(x-ww/2,Y(0),ww,Y(val)-Y(0));if(bars)p.fillText(val,x,Y(val)-3)}
 }
 }
 ['cloud','bars','av'].forEach(plot);
 E('cloud').onpointermove=ev=>{let dist=q=>(q[0]-ev.offsetX)**2+(q[1]-ev.offsetY)**2;let d=loc.reduce((a,b)=>dist(a)<dist(b)?a:b);E('hover').textContent=F(d[4],2)+' с　 ·　 '+F(d[2])+' '+xu+'　 ·　 '+F(d[3])+' '+unit};
}
R.onchange=route;V.onchange=K.onchange=S.onchange=window.onresize=draw;route()
</script></html>
