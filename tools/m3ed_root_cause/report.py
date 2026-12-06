"""One new iteration in the existing all-methods report."""
import csv,html,json,os
from pathlib import Path
import cv2,numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-rootcause-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'


def data():return json.loads((OUT/'analysis.json').read_text()) if (OUT/'analysis.json').exists() else None


def summary():
    if not data():return None
    return 'M3ED: ошибка локализуется в метрических соответствиях и модели их доверия. Есть ненадёжные CT3-наблюдения и остаточное смещение глубины; один слабый трекер всей ошибки не объясняет. CPU-диагностика, n1.'


def plot():
    a=data();motion={r['variant']:r for r in a['common_motion']};original=a['all_CT3_motion']['along_GT_ratio_on_original_pairs']
    fig,ax=plt.subplots(2,2,figsize=(13,9));ax=ax.ravel();plt.rcParams['svg.fonttype']='none'
    points=[original,motion['ct3_corrected_GT']['along_GT_ratio'],motion['lk_proxy_corrected_GT']['along_GT_ratio']]
    med=np.array([v['median'] for v in points]);errors=np.array([[v['median']-v['p10'],v['p90']-v['median']] for v in points]).T
    ax[0].bar(range(3),med,color=['#777777','#d08a31','#2871ac']);ax[0].errorbar(range(3),med,yerr=errors,fmt='none',color='black',capsize=3)
    ax[0].set_xticks(range(3),['Все CT3-точки','CT3, image-отбор','LK, те же точки']);ax[0].axhline(1,color='black',ls=':');ax[0].set_ylim(.55,1.1);ax[0].set_ylabel('Оценённый шаг / GT');ax[0].set_title('Отбор меняет результат сильнее уточнения координат\nодни 11 пар, исходная глубина, GT-вращения')
    controls={r['strategy']:r for r in a['random_controls']};random=json.loads((OUT/'random-controls.json').read_text());all_error=float(np.mean([abs(r['all_ratio']-1) for r in random]))
    values=[all_error,controls['uniform']['mean_absolute_scale_error'],controls['depth_spatial']['mean_absolute_scale_error'],controls['uniform']['selected_mean_error']]
    ax[1].bar(range(4),100*np.array(values),color=['#777777','#bbbbbb','#b191b4','#d08a31']);ax[1].set_xticks(range(4),['Все','Случайно,\nто же число','Случайно,\nглубина+место','Image-отбор']);ax[1].set_ylabel('Средняя |отношение − 1|, %');ax[1].set_title('Состав точек объясняет большую часть выигрыша\n100 случайных подмножеств, не 100 маршрутов')
    ref=json.loads((OUT/'independent-reference.json').read_text());packet=np.load(ROOT/'results/m3ed-sparse-stereo-20261205/runtime/method-input.npz');fb=float(packet['fb'])
    rows=[r for r in ref['observations'] if r['tracker']=='lk_proxy' and r['kind']=='source'];values=[(r['observed_rho']-r['reference_rho'])*fb for r in rows]
    ax[2].hist(values,bins=16,color='#d08a31',alpha=.8);ax[2].axvline(0,color='black',ls=':');ax[2].axvline(.5,color='gray',ls='--',label='σ отдельного фактора = 0,5px');ax[2].set_xlabel('Эквивалентная ошибка диспаратности, px');ax[2].set_ylabel('Число точек');ax[2].set_title('Остаточный сдвиг глубины виден и по LK-геометрии\nGT + image-LK, не независимый LiDAR-эталон');ax[2].legend(fontsize=8)
    proxy={r['variant']:r for r in a['proxy']};keys=['window_all_source_corrected','window_all_both_corrected','window_image_both_corrected','window_refined_both_corrected']
    vals=[proxy[k]['metric_gain']['median'] for k in keys];ax[3].bar(range(4),vals,color=['#777777','#b54a3d','#d08a31','#2871ac']);ax[3].axhline(1,color='black',ls=':');ax[3].set_ylim(.7,1.05);ax[3].set_xticks(range(4),['Все,\nbirth-only','Все,\n+ target depth','Image-отбор,\n+ target depth','Доводка,\n+ target depth']);ax[3].set_ylabel('Перемещение / GT, медиана 7 окон');ax[3].set_title('Исходные измерения укорачивают верную начальную геометрию\nCPU-модель стоимости, не исходный CUDA-метод')
    for axis in ax:axis.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/'rootcause.svg');fig.savefig(OUT/'rootcause.png',dpi=130);plt.close(fig)


def playback():
    packet=np.load(ROOT/'results/m3ed-sparse-stereo-20261205/runtime/method-input.npz');tracks=np.load(OUT/'candidate-tracks.npz');mapping=list(csv.DictReader((ROOT/'results/baseline-suite-20261127/m3ed-error-components/inputs/video-frame-map.csv').open()))
    display=OUT/'ride-h264.mp4'
    cap=cv2.VideoCapture(str(display));assert cap.isOpened();pts=[]
    for frame in range(len(mapping)):
        ok,img=cap.read();assert ok;pts.append(float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000)
    cap.release();assert np.all(np.diff(pts)>0)
    frames=[];overlays={}
    for row,t in zip(mapping,pts):frames.append(dict(frame=int(row['camera_frame']),record_s=float(row['camera_timestamp_s']),video_s=t))
    for count in (171,201,301,501,751,901,971,1025):
        key=f'w{count}_';q=packet[key+'query'];xy=packet[key+'tracks'];vis=packet[key+'visible'];source=packet[key+'source_precision']>0
        for j in range(12):
            valid=packet[key+'valid_query']&vis[j]&(q[:,0]<=j);ids=np.flatnonzero(valid);stride=max(1,int(np.ceil(len(ids)/150)));ids=ids[::stride];rows=[]
            for i in ids:
                cycle=bool(tracks[key+'lk_proxy_valid'][j,i] and tracks[key+'ct3_refined_valid'][j,i]);status=0 if not cycle else 1 if source[i] else 2
                rows.append([round(float(xy[j,i,0]),1),round(float(xy[j,i,1]),1),status])
            overlays[str(count-12+j)]=rows
    actual=[f['video_s']-f['record_s'] for f in frames]
    obj=dict(frames=frames,overlays=overlays,PTS_vs_record_max_difference_s=float(np.max(np.abs(actual))),scope='VideoPTS read bydecoder,sourceframe mapping retained; overlays diagnosticcachedwindows,notliveavailability')
    (OUT/'playback.json').write_text(json.dumps(obj,separators=(',',':')));return obj


def timeline(a):
    window=json.loads((OUT/'window-proxy.json').read_text())['rows'];extra=json.loads((OUT/'window-interventions.json').read_text())['rows'];ref=json.loads((OUT/'independent-reference.json').read_text())['observations'];fb=float(np.load(ROOT/'results/m3ed-sparse-stereo-20261205/runtime/method-input.npz')['fb'])
    times={r['window']:float(np.mean(r['timestamps'])) for r in a['source_coverage']};x=lambda t:70+t/123.12*760
    s='<svg id="m3edRootTimeline" viewBox="0 0 900 390" style="width:100%;height:auto;cursor:crosshair" role="img" aria-label="Время, диагностический масштаб и ошибка глубины">'
    for t in range(0,121,20):s+=f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="30" y2="340" stroke="#ddd"/><text x="{x(t):.1f}" y="370" text-anchor="middle" font-size="13">{t}с</text>'
    s+='<text x="70" y="18" font-size="14">Перемещение / GT, только CPU-прокси окон</text>'
    for label,v,col in [('all','window_all_both_corrected','#b54a3d'),('image','window_image_both_corrected','#d08a31'),('refined','window_refined_both_corrected','#2871ac')]:
        for r in window+extra:
            if r['variant']==v and r['metric_gain'] is not None:s+=f'<circle cx="{x(times[r["window"]]):.1f}" cy="{180-(r["metric_gain"]-.7)/.35*140:.1f}" r="4" fill="{col}"><title>{label}, окно {r["window"]}, gain {r["metric_gain"]:.3f}</title></circle>'
    for value in (.7,.8,.9,1.):s+=f'<text x="30" y="{180-(value-.7)/.35*140:.1f}" font-size="12">{value}</text>'
    s+='<text x="70" y="220" font-size="14">Сдвиг SGBM относительно GT+LK, эквивалент px диспаратности</text>'
    for count,t in times.items():
        values=[(r['observed_rho']-r['reference_rho'])*fb for r in ref if r['window']==count and r['tracker']=='lk_proxy' and r['kind']=='source']
        if values:s+=f'<circle cx="{x(t):.1f}" cy="{340-float(np.median(values))/.8*100:.1f}" r="4" fill="#2871ac"/>'
    s+='<line id="m3edRootCursor" x1="70" x2="70" y1="25" y2="345" stroke="#142e3b" stroke-width="2"/></svg>'
    return s


def section():
    a=data()
    if not a:return ''
    motion={r['variant']:r for r in a['common_motion']};bybias={(r['tracker'],r['kind']):r for r in a['bias']};bias=bybias['lk_proxy','source'];proxy={r['variant']:r for r in a['proxy']};random={r['strategy']:r for r in a['random_controls']}
    h='<section id="m3ed-rootcause-20261206"><h2>06.12: M3ED — где возникает ошибка масштаба</h2><p><b>'+summary()+'</b></p>'
    h+='<p>Локализация на уровне механизма: метрические опоры не согласуются с геометрией движения, а неопределённость привязки «трек → глубина» не переносится в depth-фактор. Визуальный граф может согласовать неправильную глубину с пропорционально коротким перемещением. Постоянная коррекция выходного масштаба лечит наблюдаемый эффект, но оставляет внутренний граф прежним. Точное происхождение остаточного depth-bias — SGBM, калибровка или выбор поверхности — этими данными окончательно не разделено.</p>'
    h+='<div style="padding:14px;background:#fff0d9">SP-точка → CT3-координата и проверка соответствия → выбор пикселя глубины → inverse-depth prior → BA → метрический шаг.<br><b>Проблемные границы:</b> качество/состав соответствий; остаточный сдвиг измеренной глубины; бинарная передача визуального доверия в depth-ветвь.</div>'
    svg=(OUT/'rootcause.svg').read_text();h+=svg[svg.index('<svg'):].replace('<svg ','<svg style="max-width:1300px;width:100%;height:auto" ',1)
    h+='<p>Усы на первом графике — p10–p90 по 11 парам, не доверительный интервал среднего. Все значения, включая выходящие за этот диапазон, сохранены в исходных JSON.</p><h3>Что подтвердилось, а что нельзя приписать трекеру</h3><table><tr><th>На тех же 11 парах</th><th>Шаг вдоль GT / истинный</th><th>Что меняется</th></tr>'
    for label,value,diff in [('CT3, все исходные depth-точки',a['all_CT3_motion']['along_GT_ratio_on_original_pairs']['median'],'Контроль'),('CT3, только подтверждённое image-подмножество',motion['ct3_corrected_GT']['along_GT_ratio']['median'],'Только состав наблюдений'),('LK, то же подмножество и та же глубина',motion['lk_proxy_corrected_GT']['along_GT_ratio']['median'],'Только координаты')]:h+=f'<tr><td>{label}</td><td>{value:.4f}</td><td>{diff}</td></tr>'
    h+='</table><p>GT задаёт вращения в этом диагностическом решателе; оптимизируется только перенос. Это не APE маршрута и не исправленный онлайн-метод. Сырые CT3-соответствия, не прошедшие image-проверку, имеют больше нарушений GT-эпиполярной геометрии, но непрохождение проверки не означает, что каждая такая точка ошибочна.</p>'
    match=random['depth_spatial'];h+=f'<p><b>Контроль против удобного объяснения:</b> случайный отбор того же числа точек, дополнительно совпадающий по глубинам и четвертям изображения, даёт среднюю относительную ошибку шага {100*match["mean_absolute_scale_error"]:.2f}%, image-отбор — {100*match["selected_mean_error"]:.2f}%. В {100*match["fraction_replicates_error_le_selected"]:.0f}% случайных повторов результат не хуже image-отбора. Это эмпирический контроль, не p-value. Значительная часть выигрыша объясняется составом опор; утверждение «всё исправил более точный LK» не подтверждено.</p>'
    h+=f'<h3>Сдвиг глубины сохраняется при независимых от CT3 координатах</h3><p>В {bias["points"]} общих точках рождения источник SGBM сравнивается с триангуляцией по GT-позам и image-LK. Медианный эквивалентный сдвиг — <b>+{bias["point_disparity_bias_px"]["median"]:.3f}px</b>, у {100*bias["positive_fraction"]:.1f}% точек знак положительный: inverse depth завышена, глубина занижена. Принятая σ отдельного фактора — 0,5px; это небольшое, но систематическое смещение, которое не устраняется отбраковкой больших residuals. Эталон зависит от GT-поз, калибровки и сжатого видео; это не независимая LiDAR-истина. Новая поправка по этому GT не подбиралась и в метод не внесена.</p>'
    h+='<h3>Правильная начальная геометрия тоже укорачивается</h3><table><tr><th>Оконная CPU-модель, GT-инициализация</th><th>Медиана перемещения / GT</th></tr>'
    for label,key in [('Все CT3, birth-depth','window_all_source_corrected'),('Все CT3, birth + target-depth','window_all_both_corrected'),('Image-подмножество, birth + target-depth','window_image_both_corrected'),('Те же точки, уточнение координат, birth + target-depth','window_refined_both_corrected'),('Все точки, ослабить только 2D ненадёжных','window_soft_visual_corrected'),('Все точки, ослабить 2D и связанные target-depth','window_soft_joint_corrected')]:h+=f'<tr><td>{label}</td><td>{proxy[key]["metric_gain"]["median"]:.4f}</td></tr>'
    h+='</table><p>Функция стоимости при этом уменьшается. Проверены аналитические якобианы и восстановление правильной синтетической геометрии без шума. Отдельная проверка с удалением первоначально непроецируемого ребра и строгим ограничением положительной глубины сохраняет приведённые медианы. Результат указывает на статистическую модель измерений, а не доказывает ошибку исходного CUDA-оптимизатора. Это NumPy-прокси с фиксированными GT-вращениями, известной инициализацией, своими Huber-весами и без полного жизненного цикла графа. Точность полного оригинального метода этими числами не подменяется.</p>'
    code=a['code_confidence'];h+=f'<h3>Конкретный участок кода</h3><pre>{html.escape(code["exact_executed_active_expression"])}</pre><p>В сохранённой функции TrackedDepth.rows (строка {code["line"]}) визуальный вес читается только этим предикатом. Значения 1, 0,001 и 10⁻⁸ одинаково активируют depth-наблюдение; дальше его вес определяется precision и собственным Huber-residual глубины. Координатная неопределённость трека здесь отсутствует. Это подтверждено исходным кодом и выполнением точного предиката; полный torch/CUDA BA в этой проверке не исполнялся. Нельзя механически умножать depth на произвольный визуальный вес с другими единицами: нужна отдельная вероятность корректного соответствия или совместная модель неопределённости.</p>'
    h+='<h3>Синхронно: кадр, соответствия и диагностические окна</h3><p>Зелёные точки: image-проверка пройдена и есть birth-depth. Жёлтые: проверка пройдена, birth-depth нет. Красные: CT3 без подтверждения циклом; это не GT-метка ошибки. Для читаемости показано до 150 точек. Вне восьми сохранённых окон наложение отсутствует. Время — от начала записи; графики показывают только измеренные окна, не непрерывную оценку.</p>'
    payload=json.loads((OUT/'playback.json').read_text());h+='<div class="m3ed-root-grid"><div><div style="position:relative"><video id="m3edRootVideo" controls preload="metadata" style="width:100%;display:block" src="../m3ed-root-cause-20261206/ride-h264.mp4"></video><canvas id="m3edRootOverlay" width="640" height="400" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas></div><p id="m3edRootLabel"></p><input id="m3edRootSeek" type="range" min="0" max="123.12" step="0.12" value="0" style="width:100%"></div><div>'+timeline(a)+'</div></div>'
    h+=f'<p>Источник — сохранённый rectified OVC cam0, без смены координат и масштаба изображения; H.264-копия нужна только для совместимости проигрывателя, расчёты LK использовали первоначальный MP4. Mapping video ↔ camera frame сохранён; временные метки декодера перепроверены, отличие PTS от физической шкалы до {payload["PTS_vs_record_max_difference_s"]:.6f}с учитывается проигрывателем. Наложения — диагностические сохранённые окна, их доступность при онлайн-выдаче не проверялась.</p>'
    h+='<script type="application/json" id="m3edRootData">'+json.dumps(payload,separators=(',',':'))+'</script><script>'+PLAYBACK_JS+'</script>'
    h+='<details><summary>Все оконные вмешательства и ограничения</summary><table><tr><th>Политика CPU-прокси</th><th>Медиана шага/GT</th><th>Окон</th></tr>'
    for r in a['proxy']:h+=f'<tr><td>{html.escape(r["variant"])}</td><td>{r["metric_gain"]["median"]:.4f}</td><td>{r["windows"]}</td></tr>'
    h+='</table><ul>'+''.join('<li>'+html.escape(t)+'</li>' for t in a['limitations'])+'</ul></details>'
    h+='<p><b>Что следует исправлять и проверять дальше:</b> выбирать надёжные метрические опоры с проверкой одного физического соответствия во времени и в L/R; связывать доверие к depth с качеством его привязки; отделять остаточный bias от случайного шума. Не удалять всю глубину: ранее birth-only ухудшал полный M3ED. Независимая проверка на исходных PNG/depth/LiDAR и парный полный запуск оригинального графа ещё нужны; GPU-сервер в этот час недоступен. Выводы остаются review:draft.</p></section><style>.m3ed-root-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}.m3ed-root-grid>div{min-width:0}@media(max-width:750px){.m3ed-root-grid{grid-template-columns:1fr}}#m3ed-rootcause-20261206{overflow-wrap:anywhere}#m3ed-rootcause-20261206 table{font-size:13px}</style>'
    return h


PLAYBACK_JS=r'''(()=>{const data=JSON.parse(document.getElementById('m3edRootData').textContent),video=document.getElementById('m3edRootVideo'),canvas=document.getElementById('m3edRootOverlay'),ctx=canvas.getContext('2d'),seek=document.getElementById('m3edRootSeek'),label=document.getElementById('m3edRootLabel'),cursor=document.getElementById('m3edRootCursor'),svg=document.getElementById('m3edRootTimeline');
function nearest(value,key){let lo=0,hi=data.frames.length-1;while(lo<hi){const mid=Math.floor((lo+hi)/2);if(data.frames[mid][key]<value)lo=mid+1;else hi=mid;}if(lo>0&&Math.abs(data.frames[lo-1][key]-value)<Math.abs(data.frames[lo][key]-value))lo--;return data.frames[lo];}
function show(frame){seek.value=frame.record_s;const x=70+frame.record_s/123.12*760;cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);ctx.clearRect(0,0,640,400);const rows=data.overlays[String(frame.frame)]||[];for(const [x,y,kind] of rows){ctx.beginPath();ctx.arc(x,y,2.4,0,2*Math.PI);ctx.fillStyle=['#e05252','#3bdf76','#ffe16b'][kind];ctx.fill();}label.textContent='Кадр '+frame.frame+' · '+frame.record_s.toFixed(2)+'с · '+(rows.length?'диагностические точки':'вне сохранённых окон');}
video.addEventListener('timeupdate',()=>show(nearest(video.currentTime,'video_s')));seek.addEventListener('input',()=>{const f=nearest(Number(seek.value),'record_s');video.currentTime=f.video_s;show(f);});svg.addEventListener('click',event=>{const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse()),t=Math.max(0,Math.min(123.12,(p.x-70)/760*123.12)),f=nearest(t,'record_s');video.currentTime=f.video_s;show(f);});show(data.frames[0]);})();'''


if __name__=='__main__':plot();playback();print(summary())
