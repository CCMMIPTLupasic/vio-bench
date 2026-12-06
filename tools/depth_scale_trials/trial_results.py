"""One-topic report and KG updates from preserved depth/scale artifacts."""
import html,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-scale-trials-20261203'

def paired():
    import numpy as np
    result={}
    for case in ('m3ed','rosario','park','garden','terrasentia'):
        data={}
        for variant in ('drop','all','late'):
            out=D/'gpu/jobs'/case/variant/'full'
            if not (out/'result.json').exists():break
            folder=out/'gyro_online/heading';file=folder/('common_gt_aligned.txt' if case=='park' else 'matched_position_eval.txt')
            if not file.exists():break
            data[variant]=np.loadtxt(file,ndmin=2)
        if len(data)!=3:continue
        keys=None
        for a in data.values():
            current=np.rint(a[:,0]*1e6).astype('int64');keys=current if keys is None else np.intersect1d(keys,current)
        if len(keys)<8:continue
        selected={}
        for name,a in data.items():
            current=np.rint(a[:,0]*1e6).astype('int64');ix=np.searchsorted(current,keys)
            assert np.array_equal(current[ix],keys)
            selected[name]=a[ix]
        gt=selected['drop'][:,4:7];values={}
        for name,a in selected.items():
            assert np.allclose(gt,a[:,4:7],rtol=0,atol=1e-5)
            x=a[:,1:4]-a[:,1:4].mean(0);g=gt-gt.mean(0);u,_,v=np.linalg.svd(x.T@g)
            aligned=x@u@np.diag([1,1,np.linalg.det(u@v)])@v
            values[name]=float(np.sqrt(np.mean(np.sum((aligned-g)**2,axis=1))))
        result[case]=dict(GT=len(keys),APE_SE3_m=values,protocol='intersection of identical reference timestamps/positions; one SE3scale1 per variant')
    (D/'gpu-paired.json').write_text(json.dumps(result,indent=2));return result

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
            s['metrics']['emitted_poses']=r['gyro_summary']['emitted_frames']
            ref=dict(kind='result',uri='proj://'+str(result.relative_to(ROOT)))
            if ref not in s['raw']:s['raw'].append(ref)
        elif error.exists():
            s['status']='failed';ref=dict(kind='error',uri='proj://'+str(error.relative_to(ROOT)))
            if ref not in s['raw']:s['raw'].append(ref)
        elif task.exists():s['status']='running'
        if case=='terrasentia' and variant=='drop' and mode=='full' and (D/'resource-contention.json').exists():
            s['config']['resource_caveat']='Foreign GPU process overlapped; wall and device peak are not isolated; allocated/reserved remain per-process.'
            ref=dict(kind='resource_contention',uri='proj://results/depth-scale-trials-20261203/resource-contention.json')
            if ref not in s['raw']:s['raw'].append(ref)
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
    contention=D/'resource-contention.json'
    if contention.exists():
        h+='<p><b>Конкуренция за GPU:</b> при полном Terra/drop другой пользователь запустил процесс примерно одновременно с нашим. Зафиксировано около8,9ГБ чужой памяти и0,52ГБ нашего процесса. Wall и device-пик этой попытки нельзя трактовать как изолированное потребление нашего метода; PyTorch allocated/reserved относятся к нашему процессу. Точность оценивается по сохранённой траектории. Основание: resource-contention.json.</p>'
    state=D/'gpu/state.json'
    if state.exists():h+='<p>Последнее сохранённое состояние очереди: '+html.escape(state.read_text())+'</p>'
    elif (D/'gpu-launch.json').exists():h+='<p>Серия поставлена в ограниченную очередь существующей GPU-машины; ждёт освобождения чужого процесса. Завершение и сбор выполняет детерминированный callback без опроса моделью.</p>'
    else:h+='<p>GPU-серия подготовлена; запуск ещё не подтверждён.</p>'
    found=[]
    for path in (D/'gpu/jobs').glob('*/*/full/result.json'):
        r=json.loads(path.read_text());a=r['methods'].get('heading',{});mem=r['memory']
        found.append(r)
        if len(found)==1:h+='<table><tr><th>Датасет/вариант</th><th>Heading APE/GT</th><th>Обработано/выдано поз</th><th>Wall/запись,с</th><th>p50/p95,с</th><th>GPU alloc/reserved/device,MiB</th></tr>'
        h+='<tr><td>'+html.escape(r['case']+'/'+r['variant'])+'</td><td>'+n(a.get('common_gt_ape_se3_m',float('nan')))+' / '+str(a.get('common_gt_used'))+'</td><td>'+str(r['processed_frames'])+' / '+str(r['gyro_summary']['emitted_frames'])+'</td><td>'+n(r['wall_total_s'])+' / '+n(r['duration_s'])+'</td><td>'+n(r['frame_p50_s'])+' / '+n(r['frame_p95_s'])+'</td><td>'+ '/'.join(n(v) for v in (mem['peak_allocated_mib'],mem['peak_reserved_mib'],r['sampled_device_peak_MiB']))+'</td></tr>'
    if found:h+='</table>'
    pairs=paired()
    if pairs:
        h+='<p><b>Heading на строгом пересечении GT трёх новых вариантов:</b> '
        for case,r in pairs.items():h+=html.escape(case)+': '+', '.join(k+' '+n(v)+'м' for k,v in r['APE_SE3_m'].items())+'; GT '+str(r['GT'])+'. '
        h+='</p>'
    failures=list((D/'gpu/jobs').glob('*/*/*/error.txt'))
    if failures:h+='<p>Неуспешные попытки: '+html.escape(', '.join(str(f.parent.relative_to(D/'gpu/jobs')) for f in failures))+'. Логи сохранены; не считать их полными траекториями.</p>'
    h+='<p>Лимиты: существующая GPU, последовательно, до45мин/job и3ч на этап вместе с ожиданием; без платных ресурсов. Отдельно сохраняются wall/длительность, p50/p95 кадра, allocated/reserved/device и RAM. GPU alloc — живые tensor allocation PyTorch, reserved — резерв его allocator, device — вся занятая память устройства; это разные величины.</p><p>Fast-FoundationStereo и UniDepthV2 в эту очередь не включены. Внешние датчики и включение акселерометра не имитировались. Источники: results/depth-scale-trials-20261203; exp/*-scale-*-20261203 и exp/*-depth-*-20261203. Выводы review:draft.</p></section>'
    return h
