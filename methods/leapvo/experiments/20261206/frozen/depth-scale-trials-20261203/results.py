"""One-topic report and KG updates from preserved experiment artifacts."""
import html,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-scale-trials-20261203'

def record():
    import yaml
    for path in (D/'anchor-results').glob('*/*/result.json'):
        r=json.loads(path.read_text());node=ROOT/'kg/nodes/exp'/f'{r["case"]}-scale-{r["mode"]}-20261203.md'
        _,head,body=node.read_text().split('---',2);s=yaml.safe_load(head)
        s.update(status='done',metrics={k:r[k] for k in ('APE_m','baseline_APE_m','GT','poses','updates','gain_min','gain_max','filter_CPU_wall_s','duration_s')})
        s['raw']=[dict(kind='result',uri='proj://'+str(path.relative_to(ROOT))),dict(kind='setup',uri='proj://'+str(path.with_name('setup.json').relative_to(ROOT)))]
        node.write_text('---\n'+yaml.safe_dump(s,sort_keys=False,allow_unicode=True)+'---'+body)
    for node in (ROOT/'kg/nodes/exp').glob('*-depth-*-20261203.md'):
        _,head,body=node.read_text().split('---',2);s=yaml.safe_load(head)
        cfg=s.get('config',{});case=cfg.get('case');variant=cfg.get('variant');mode=cfg.get('run_mode')
        if not case or not variant or not mode:continue
        out=D/'gpu/jobs'/case/variant/mode;result=out/'result.json';error=out/'error.txt';task=out/'task.json'
        if result.exists():
            r=json.loads(result.read_text());s.update(status='done',metrics={k:r[k] for k in ('processed_frames','wall_total_s','duration_s','ratio','frame_p50_s','frame_p95_s','sampled_device_peak_MiB')})
            if 'heading' in r['methods']:s['metrics'].update(heading_APE_m=r['methods']['heading']['common_gt_ape_se3_m'],GT=r['methods']['heading']['common_gt_used'])
            s['raw'].append(dict(kind='result',uri='proj://'+str(result.relative_to(ROOT))))
        elif error.exists():s['status']='failed';s['raw'].append(dict(kind='error',uri='proj://'+str(error.relative_to(ROOT))))
        if task.exists():
            ref=dict(kind='clearml',uri='clearml://'+json.loads(task.read_text())['id'])
            if ref not in s['raw']:s['raw'].append(ref)
        node.write_text('---\n'+yaml.safe_dump(s,sort_keys=False,allow_unicode=True)+'---'+body)

def section():
    f=D/'anchor-summary.json'
    if not f.exists():return ''
    rows=json.loads(f.read_text());n=lambda x:f'{x:.3f}'
    h='<section id="depth-scale-trials-20261203"><h2>03.12: первые проверки глубины и масштаба</h2><p><b>15 CPU-replay завершены; универсального улучшения нет.</b> Вариант с допуском малых хорд по эвристической относительной неопределённости улучшает Rosario и Terra, ухудшает Park/Garden. Снятие абсолютного ограничения gain само по себе на этих окнах результата не меняет. Параметры фиксировались до расчёта; GT не используется фильтром.</p><table><tr><th>Датасет</th><th>Исходный heading,м</th><th>Прежний корректор,м</th><th>Ограничение приращения,м</th><th>Допуск по информации,м</th><th>Поправки / GT</th></tr>'
    for case in ('m3ed','rosario','park','garden','terrasentia'):
        r={x['mode']:x for x in rows if x['case']==case};a=r['original'];b=r['information']
        h+=f'<tr><td>{case}</td><td>{n(a["baseline_APE_m"])}</td><td>{n(a["APE_m"])}</td><td>{n(r["innovation"]["APE_m"])}</td><td>{n(b["APE_m"])}</td><td>{b["updates"]} / {b["GT"]}</td></tr>'
    h+='</table><p>Один глобальный SE(3), масштаб1; те же GT-отметки и плечо маркера/антенны. Terra: GPS XY с условнымZ0. Для каждого фильтра проверены два причинных префикса. N=1, отдельного тестового маршрута нет. Поправки применяются только к будущим шагам после готовности стереоокна и правого соседа. Это сохранённые стереоизмерения240углов/1,8с раз в9с; адаптивная длина самого окна ещё не реализована.</p>'
    h+='<p>В information-варианте явно задана эвристика: 5см ошибки переноса и10% ошибки стереомасштаба, допуск относительной σ&lt;0,3. Это не откалиброванная covariance. Она допускает малые перемещения, но не распознаёт систематическую ошибку стерео на Park/Garden. Порог не подбирался по показанной APE. Дальнейшие ручные изменения порога по этим пяти результатам не выполнялись.</p>'
    h+='<h3>Парный GPU-этап: all / drop / late-depth</h3><p>Подготовлены15 полных вариантов на пяти датасетах и отдельные smoke-проверки. Все используют одни сохранённые SP/CT3 query/track-кеши, прежние исправления M3ED/Rosario, live gyro-heading и акселерометрOFF. Cached BA/emit не включает стоимость инференса SP/CT3. Late-depth допускает ранее безглубинную точку после минимум3 разных target-кадров с диапазоном≥4кадра и согласованной приведённой глубиной. Повтор BA-итерации не добавляет подтверждений. Это консервативный gate-прототип: неопределённость поз пока не откалибрована, систематическая согласованная ошибка может пройти.</p>'
    state=D/'gpu/state.json'
    if state.exists():h+='<p>Последнее сохранённое состояние очереди: '+html.escape(state.read_text())+'</p>'
    elif (D/'gpu-launch.json').exists():h+='<p>Серия поставлена в ограниченную очередь существующей GPU-машины; ждёт освобождения чужого процесса. Завершение и сбор выполняет детерминированный callback без опроса моделью.</p>'
    else:h+='<p>GPU-серия подготовлена; запуск ещё не подтверждён.</p>'
    found=[]
    for path in (D/'gpu/jobs').glob('*/*/full/result.json'):
        r=json.loads(path.read_text());a=r['methods'].get('heading',{});mem=r['memory']
        found.append(r)
        if len(found)==1:h+='<table><tr><th>Датасет/вариант</th><th>Heading APE/GT</th><th>Кадры</th><th>Wall/запись,с</th><th>p50/p95,с</th><th>GPU alloc/reserved/device,MiB</th></tr>'
        h+='<tr><td>'+html.escape(r['case']+'/'+r['variant'])+'</td><td>'+n(a.get('common_gt_ape_se3_m',float('nan')))+' / '+str(a.get('common_gt_used'))+'</td><td>'+str(r['processed_frames'])+'</td><td>'+n(r['wall_total_s'])+' / '+n(r['duration_s'])+'</td><td>'+n(r['frame_p50_s'])+' / '+n(r['frame_p95_s'])+'</td><td>'+ '/'.join(n(v) for v in (mem['peak_allocated_mib'],mem['peak_reserved_mib'],r['sampled_device_peak_MiB']))+'</td></tr>'
    if found:h+='</table>'
    failures=list((D/'gpu/jobs').glob('*/*/*/error.txt'))
    if failures:h+='<p>Неуспешные попытки: '+html.escape(', '.join(str(f.parent.relative_to(D/'gpu/jobs')) for f in failures))+'. Логи сохранены; не считать их полными траекториями.</p>'
    h+='<p>Лимиты: существующая GPU, последовательно, до45мин/job и3ч на этап вместе с ожиданием; без платных ресурсов. Отдельно сохраняются wall/длительность, p50/p95 кадра, allocated/reserved/device и RAM. GPU alloc — живые tensor allocation PyTorch, reserved — резерв его allocator, device — вся занятая память устройства; это разные величины.</p><p>Fast-FoundationStereo и UniDepthV2 в эту очередь не включены. Внешние датчики и включение акселерометра не имитировались. Источники: results/depth-scale-trials-20261203; exp/*-scale-*-20261203 и exp/*-depth-*-20261203. Выводы review:draft.</p></section>'
    return h
