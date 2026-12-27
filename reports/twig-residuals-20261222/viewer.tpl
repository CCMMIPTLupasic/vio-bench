<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TWIG · ошибки движения</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:34px 32px 55px;max-width:1240px;font:16px/1.48 -apple-system,BlinkMacSystemFont,Arial,sans-serif;color:#142d42;background:#fff}h1{font-size:clamp(27px,4vw,41px);margin:7px 0 25px;line-height:1.13;letter-spacing:-.03em}h2{font-size:18px;margin:6px 0}header{font-weight:700;letter-spacing:.14em;color:#007569;font-size:12px}nav,.tools{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0;align-items:center}nav{border-bottom:1px solid #d5e0e5;gap:20px;margin-bottom:20px}button,select{font:inherit;background:white;border-radius:6px;border:1px solid #c8d6dd;color:#142d42;padding:7px 12px;max-width:100%}button{cursor:pointer}select{font-weight:600}nav button{padding:9px 0;border-radius:0;border:0;border-bottom:3px solid transparent;color:#4f6472;font-weight:600}nav button.active{border-color:#007569;color:#007569}p{margin:8px 0 13px}small,.hint,footer{font-size:14px;color:#516675}footer{margin-top:30px;border-top:1px solid #d5e0e5;padding-top:13px}a{color:#176093}.grid{display:grid;grid-template-columns:1.55fr 1fr;gap:28px;align-items:start}.gallery{display:grid;grid-template-columns:1fr 1fr;gap:14px}canvas{width:100%;display:block;touch-action:pan-y}#time,#scatter{height:345px;cursor:crosshair}#sample{height:209px}input{width:100%;accent-color:#007569}#reading,#info{font-size:16px;color:#154557;font-weight:600;font-variant-numeric:tabular-nums;margin:10px 0;padding:12px 16px;background:#eff6f6;border-left:3px solid #007569}#reading{min-height:48px}#legend{font-size:14px;margin:4px 0 12px}.green{color:#007569}.red{color:#af4922}#shots canvas{cursor:crosshair}section[hidden],*[hidden]{display:none!important}.axis{color:#496d80}label{font-size:14px;font-weight:600}#imgcap{margin-top:12px}.box{padding-top:10px}.link{font-weight:600}#cross{font-size:14px;margin:0 0 13px}.label{font-size:14px;font-weight:600;margin:8px 0}#crop{max-width:400px}#detail{display:flex;gap:20px;align-items:center}#detail p{flex:1} @media(max-width:760px){body{padding:18px 15px}.grid,.gallery{display:block}nav{gap:10px;font-size:14px}nav button{padding-bottom:4px}.box{padding-top:15px}#time,#scatter{height:260px}#detail{display:block}#crop{max-width:100%}}
</style>
<header>TWIG-VIO　 /　 ЛАБОРАТОРИЯ ОШИБОК</header><h1>Где теряется точность движения</h1>
<nav id="tabs"><button class="active">Гироскоп</button><button>Скорость</button><button>Пары M3ED</button><button>Пиксели Middlebury</button></nav>
<div class="tools"><select id="route" aria-label="Запись"></select><select id="option" aria-label="Показатель"></select><button id="peak">К максимуму ошибки</button><button id="zoom">Увеличить участок</button></div>
<p id="intro"></p>
<section id="charts">
<div class="grid"><div class="box"><h2 id="lineTitle"></h2><canvas id="time"></canvas></div><div class="box"><h2 id="cloudTitle"></h2><canvas id="scatter"></canvas></div></div>
<div id="reading"></div><input id="slider" type="range" min="0" aria-label="Номер интервала">
<p class="hint">Нажмите на график или передвиньте ползунок. Обе диаграммы выделяют один и тот же интервал. Время отсчитано от начала доступного фрагмента.</p>
<h2 id="auxTitle"></h2><div id="legend"></div><canvas id="sample"></canvas>
</section>
<section id="shots" hidden><div class="gallery"><div><div class="label">Первый кадр</div><canvas id="left"></canvas></div><div><div class="label">Следующий кадр</div><canvas id="right"></canvas></div></div>
<div id="info"></div><div id="detail"><canvas id="crop"></canvas><p id="imgcap"></p></div></section>
<p id="note" class="hint"></p>
<footer>Источники　 <a href="https://m3ed.io/data_overview/folderst/">M3ED</a>　 <a href="https://projects.asl.ethz.ch/datasets/euroc-mav/">EuRoC</a>　 <a href="https://vision.middlebury.edu/flow/data/">Middlebury Flow</a>　 ·　 Все графики и кадры встроены в файл.</footer>
<script>
const {data,pairs,mb}=__BUNDLE__;
const el=k=>document.getElementById(k),txt=(id,s)=>el(id).textContent=s;
const G='#007569',O='#b5471f',B='#3568aa',N='#142d42',S='#587083',L='#e0e9eb';
const names={sand:'M3ED · Sand 1',m3ed:'M3ED · Tree Tunnel',ponds:'M3ED · Ponds Short',city:'M3ED · UCity',spot_easy:'M3ED · Spot Easy 1',spot_hard:'M3ED · Spot Hard',easy2:'M3ED · Spot Easy 2',road1:'M3ED · Spot Road 1',plaza:'M3ED · Spot Penno',mh05:'EuRoC · MH05',winter:'FoMo · зима',summer:'FoMo · лето',rosario:'Rosario 03'};
let mode=0,n='sand',series=[],cur=0,zoom=false,plots={},pick=0,imgs=[],obj,unit,task=0;
function list(id,rows){el(id).replaceChildren(...rows.map(([v,s])=>new Option(s,v)))}
const fmt=(x,k=3)=>Number.isFinite(+x)?Number(x).toFixed(k).replace('.',','):'—';
function change(m){
 mode=m; [ ...el('tabs').children ].forEach((x,i)=>x.classList.toggle('active',i===m));
 el('shots').hidden=m<2;el('charts').hidden=m>=2;el('zoom').hidden=m>=2;
 let routes=m===3?mb.map((a,i)=>[i,a.name]):Object.entries(names).filter(([k])=>m===0||(m===1&&k!='mh05')||(m===2&&pairs[k]));
 list('route',routes);el('route').value=m===3?'0':m===2?'city':m===1?'winter':'sand'; select()
}
function select(){
 n=el('route').value;
 let opts=mode===0?(data[n].short?[['short','Окно 0,1 с'],['long','Окно 1 с'],...(n=='mh05'?[['shortbias','0,1 с с поправкой из эталона'],['longbias','1 с с поправкой из эталона']]:[])]:[['gap','Только расхождение с PnP']]):mode===1?[['v10','Окно 1 с'],['v5','Окно 0,5 с'],['v20','Окно 2 с']]:mode===2?[[2,'Максимальный риск с PnP'],[1,'Медианный риск'],[0,'Низкий риск']]:[[0,'Принятые треки']];
 list('option',opts);load()
}
function load(){
 zoom=false;task++;txt('zoom','Увеличить участок');txt('peak',mode<2?'К максимуму ошибки':mode===2?'К самому рискованному треку':'К самому большому промаху');
 if(mode>=2){loadPics(task);return}
 let k=el('option').value, speed=mode===1, gap=k==='gap';unit=speed?'м/с':'°/с';
 series=data[n][k].filter(r=>r[3]!=null);cur=series.reduce((a,r,i)=>Math.abs(r[3])>Math.abs(series[a][3])?i:a,0);
 el('slider').max=series.length-1;
 txt('intro',gap?'Эталонных углов нет. Показана разность вращений IMU и визуального PnP вокруг оси камеры, направленной вверх. Обе оценки могут ошибаться.':speed?'Скорость за окно равна расстоянию между его концами, делённому на длительность. Положительная ошибка означает завышение скорости.':(k.endsWith('bias')?'Из сырых показаний вычтено смещение из эталонной оценки EuRoC. Это диагностический контроль.':'Использован сырой гироскоп без вычитания смещения.')+' Ошибка — проекция расхождения поворотов на вертикаль, делённая на длительность окна.');
 if(gap)txt('peak','К максимуму расхождения');
 txt('lineTitle',(gap?'Расхождение':'Ошибка')+' по времени, '+unit);
 txt('cloudTitle',gap?'Расхождение и скорость вращения':speed?'Ошибка и эталонная скорость':'Ошибка и темп поворота');
 txt('auxTitle',speed?'Скорость по траекториям, м/с':'Угловая скорость, °/с');
 txt('legend',gap?'Зелёный — IMU. Синий — визуальный поворот.':'Зелёный — эталон. Синий — '+(speed?'одометрия.':'гироскоп.'));
 const ae=series.map(x=>Math.abs(x[3])).sort((a,b)=>a-b);
 txt('note',series.length+' окон. Медиана модуля '+fmt(ae[Math.floor(ae.length*.5)])+' '+unit+', 95-й процентиль '+fmt(ae[Math.floor(ae.length*.95)])+' '+unit+'. '+(speed?(n.includes('spot')||['easy2','plaza','road1'].includes(n)?'Отдельная ветка KLT с синхронизацией.':'Основная ветка TWIG.'):'Знак соответствует вращению вокруг положительной оси. В 3D разность проекций двух углов может слегка отличаться от проекции их относительного поворота.')+' Соседние длинные окна перекрываются.');
 draw()
}
function ctx(id,h){
 const c=el(id),w=c.clientWidth,d=Math.min(devicePixelRatio||1,2);
 h=h||c.clientHeight;c.width=w*d;c.height=h*d;let a=c.getContext('2d');a.scale(d,d);return [a,w,h]
}
function graph(id,ids,ix,ys,caption){
 let [a,w,h]=ctx(id),l=58,r=w-15,t=12,b=h-49,sc=id==='scatter',v=ids.map(i=>series[i]);
 let xx=v.map(z=>z[ix]),yy=v.flatMap(z=>ys.map(y=>z[y]));
 let lo=Math.min(...xx),hi=Math.max(...xx),bot=Math.min(...yy,0),top=Math.max(...yy,0);if(hi===lo)hi+=1;
 let pad=(top-bot||1)*.08;top+=pad;bot-=pad;
 const X=x=>l+(x-lo)*(r-l)/(hi-lo),Y=y=>b-(y-bot)*(b-t)/(top-bot);
 a.font='12px Arial';a.fillStyle=S;a.textAlign='right';
 for(let j=0;j<=4;j++){let v=bot+(top-bot)*j/4;a.strokeStyle=L;a.beginPath();a.moveTo(l,Y(v));a.lineTo(r,Y(v));a.stroke();a.fillText(fmt(v,top-bot>15?1:2),l-8,Y(v)+4)}
 a.textAlign='center';let ticks=w<385?3:5;
 for(let j=0;j<=ticks;j++){let v=lo+(hi-lo)*j/ticks;a.fillText(fmt(v,hi-lo>20?0:1),Math.min(w-20,X(v)),b+18)}
 a.fillText(caption,(l+r)/2,h-5);a.strokeStyle='#92a9b5';a.beginPath();a.moveTo(l,Y(0));a.lineTo(r,Y(0));a.stroke();
 let loc=[];
 ys.forEach((y,j)=>{
   a.strokeStyle=j?B:G;a.lineWidth=j?1.2:1.55;a.fillStyle='#00756962';a.beginPath();
   v.forEach((z,k)=>{let x=X(z[ix]),p=Y(z[y]);if(!j)loc.push([x,p,ids[k]]);
   if(sc){a.beginPath();a.arc(x,p,2.25,0,Math.PI*2);a.fill()}else if(k===0||z[0]-v[k-1][0]>.35)a.moveTo(x,p);else a.lineTo(x,p)});if(!sc)a.stroke()
 });
 let z=series[cur];if(!sc){a.strokeStyle=O;a.lineWidth=1;a.beginPath();a.moveTo(X(z[ix]),t);a.lineTo(X(z[ix]),b);a.stroke()}
 a.fillStyle=O;a.beginPath();a.arc(X(z[ix]),Y(z[ys[0]]),4.6,0,Math.PI*2);a.fill();plots[id]=loc
}
function draw(){
 if(mode>=2)return;
 let v=series[cur],ix=series.map((_,i)=>i).filter(i=>!zoom||Math.abs(series[i][0]-v[0])<8);
 graph('time',ix,0,[3],'Время, с');graph('scatter',ix,1,[3],mode===1?'Эталонная скорость, м/с':el('option').value==='gap'?'Гироскоп, °/с':'Эталонный поворот, °/с');graph('sample',ix,0,[1,2],'Время, с');
 txt('reading',fmt(v[0],2)+' с　 ·　 '+(el('option').value==='gap'?'IMU ':'Эталон ')+fmt(v[1])+'　 ·　 '+(mode===1?'TWIG ':el('option').value==='gap'?'PnP ':'Гироскоп ')+fmt(v[2])+'　 ·　 '+(el('option').value==='gap'?'Разность ':'Ошибка ')+fmt(v[3])+' '+unit);el('slider').value=cur
}
function loadPics(token){
 let mbMode=mode===3;obj=mbMode?mb[n]:pairs[n][+el('option').value];let d=obj.info;
 txt('intro',mbMode?'Кликните по точке. В правом кадре бирюзовый крест показывает разметку, оранжевый круг — ответ KLT. У всех показанных треков ошибка возврата меньше 0,5 пикселя.':'Пара '+d?.frame+' → '+(+d?.frame+1)+', середина интервала '+fmt(+d?.t,2)+' с. Бирюзовый цвет означает меньший риск промаха, оранжевый — больший. Кликните по интересующей точке.');
 txt('note',mbMode?'Показаны все принятые точки с разметкой движения пикселей. Начальная точка и разметка показаны на разных кадрах.':('Положение в распределении риска пар '+fmt(+d.rank*100,1)+'%. Ошибка угла PnP '+fmt(+d.pnp_deg)+'°. Ошибка скорости за 1 с '+fmt(+d.dv)+' м/с. Оценка риска перенесена с Middlebury. Для M3ED нет разметки соответствий.'));
 imgs=obj.imgs.map(s=>{let i=new Image();i.src=s;return i});
 Promise.all(imgs.map(i=>i.decode())).then(()=>{if(task===token)peak()})
}
function peak(){
 if(mode<2){cur=series.reduce((a,z,i)=>Math.abs(z[3])>Math.abs(series[a][3])?i:a,0);draw();return}
 let k=mode===3?6:4;pick=obj.points.reduce((a,p,i)=>p[k]>obj.points[a][k]?i:a,0);pics()
}
function pics(){
 let p=obj.points[pick],m=mode===3;
 function point(a,x,y,r,color,cross=false){
  a.beginPath();a.strokeStyle=color;a.lineWidth=r>5?2.4:1.5;if(cross){a.moveTo(x-r,y);a.lineTo(x+r,y);a.moveTo(x,y-r);a.lineTo(x,y+r)}else a.arc(x,y,r,0,Math.PI*2);a.stroke()
 }
 imgs.forEach((im,k)=>{
  let c=el(k?'right':'left');c.width=im.width;c.height=im.height;let a=c.getContext('2d');a.drawImage(im,0,0);
  obj.points.forEach(q=>{let r=m?Math.min(q[6]/3,1):Math.min(1,q[4]*1.5);point(a,q[2*k],q[2*k+1],2.65,'rgb('+[Math.round(22+229*r),Math.round(230-131*r),Math.round(219-195*r)].join(',')+')')});
  let x=p[2*k],y=p[2*k+1];point(a,x,y,10,'black');point(a,x,y,8,k?'#ff7829':'#fff');if(k&&m)point(a,p[4],p[5],8,'#00ffda',true)
 });
 let c=el('crop');c.width=400;c.height=220;let a=c.getContext('2d');a.imageSmoothingEnabled=false;a.drawImage(imgs[1],p[2]-40,p[3]-22,80,44,0,0,400,220);point(a,200,110,9,'#ff7829');if(m)point(a,200+(p[4]-p[2])*5,110+(p[5]-p[3])*5,9,'#00ffda',true);
 txt('info','Точка ('+p[0]+', '+p[1]+')　 ·　 '+(m?'Промах '+fmt(p[6])+' px':'Оценка риска '+fmt(p[4],2))+'　 ·　 Возврат '+fmt(p[m?7:5])+' px　 ·　 Разность яркости '+fmt(p[m?8:6],1));
 txt('imgcap',m?'Увеличенный фрагмент второго кадра. Промах — расстояние от KLT до размеченной точки. Возврат — расстояние от начальной точки после трекинга туда и обратно.':'Фрагмент второго кадра. Отклонение от эпиполярной линии '+fmt(Math.abs(p[7]))+' px. В него входят погрешности позы, времени и калибровки. Разметки истинной точки здесь нет.')
}
[...el('tabs').children].forEach((b,i)=>b.onclick=()=>change(i));
el('route').onchange=select;el('option').onchange=load;el('slider').oninput=e=>{cur=+e.target.value;draw()};el('peak').onclick=peak;el('zoom').onclick=()=>{zoom=!zoom;txt('zoom',zoom?'Вся запись':'Увеличить участок');draw()};
for(let id of ['time','scatter','sample'])el(id).onclick=e=>{
 let dist=p=>(p[0]-e.offsetX)**2+(id==='scatter'?(p[1]-e.offsetY)**2:0);cur=plots[id].reduce((a,p)=>dist(p)<dist(a)?p:a)[2];draw()
};
for(let id of ['left','right'])el(id).onclick=e=>{
 let c=el(id),x=e.offsetX*c.width/c.clientWidth,y=e.offsetY*c.height/c.clientHeight,k=id==='left'?0:2;
 let dist=p=>(p[k]-x)**2+(p[k+1]-y)**2;pick=obj.points.reduce((i,p,j)=>dist(p)<dist(obj.points[i])?j:i,0);pics()
};
window.onresize=draw;change(0)
</script></html>
