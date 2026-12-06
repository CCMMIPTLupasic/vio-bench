"""Final paired results and deeper CPU diagnosis, from JSON only."""
import html,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-scale-trials-20261203';A=D/'diagnosis-20261204'

def summary():
    f=A/'diagnosis.json'
    if not f.exists():return None
    x=json.loads(f.read_text());t=x['terrasentia'];m=x['m3ed']
    text=('04.12: завершены15/15 full и15/15 smoke all/drop/late-depth, без ошибок. '
            f'Terra,1773общихGPS: drop {t["drop"]["SE3_APE_m"]:.3f}м, all {t["all"]["SE3_APE_m"]:.3f}м, late {t["late"]["SE3_APE_m"]:.3f}м. '
            f'M3ED: drop {m["drop"]["SE3_APE_m"]:.3f}м, late {m["late"]["SE3_APE_m"]:.3f}м; n1, небольшой эффект. '
            'Один универсально лучший depth-gate не найден. Cached SP/CT3, gyro-heading, акселерометрOFF; стоимость SP/CT3-инференса исключена из времени.')
    anchors=D/'ct3-scale-summary.json'
    if anchors.exists():
        late=next(r for r in json.loads(anchors.read_text()) if r['variant']=='late')
        text=f'Новый причинный CPU-replay M3ED CT3/late + стереоякоря: {late["baseline_APE_m"]:.3f}→{late["corrected_APE_m"]:.3f}м на{late["GT"]}GT; это не полный live-прогон. '+text
    return text

def section():
    if not (A/'diagnosis.json').exists():return ''
    x=json.loads((A/'diagnosis.json').read_text());n=lambda v:f'{v:.3f}'
    h='<section id="depth-scale-final-20261204"><h2>04.12: все парные прогоны готовы; почему late-depth не спасает Terra</h2><p><b>'+html.escape(summary())+'</b></p>'
    h+='<table><tr><th>Датасет</th><th>All-depth APE,м</th><th>Drop APE,м</th><th>Late APE,м</th><th>Общие GT</th></tr>'
    for c,r in x.items():
        h+='<tr><td>'+c+'</td>'+''.join('<td>'+n(r[m]['SE3_APE_m'])+'</td>' for m in ('all','drop','late'))+'<td>'+str(r['all']['GT'])+'</td></tr>'
    h+='</table><p>Все15 вариантов используют одни SP/CT3 query/track-кеши; M3ED/Rosario сохраняют прежнюю поправку геометрии. Один SE(3), масштаб1 на весь маршрут; GT — строгое пересечение трёх новых вариантов с проверкой одинаковых reference positions. Выбор лучшего режима отдельно по GT каждого датасета здесь не объявляется единым алгоритмом. Это не сравнение нового CT3 с прежним LK: CPU-stereo результат M3ED4,455м относится к другому, LK-фронтенду.</p>'
    anchors=D/'ct3-scale-summary.json'
    if anchors.exists():
        h+='<h3>M3ED: независимые стереоякоря на новых CT3-траекториях</h3><table><tr><th>Вариант CT3</th><th>APE до,м</th><th>После причинной стереокоррекции,м</th><th>Общие GT / поправки</th></tr>'
        for r in json.loads(anchors.read_text()):h+=f'<tr><td>{r["variant"]}</td><td>{r["baseline_APE_m"]:.3f}</td><td>{r["corrected_APE_m"]:.3f}</td><td>{r["GT"]} / {r["updates"]}</td></tr>'
        h+='</table><p>Новые CPU-replay зарегистрированы до расчёта; фильтр и измеренные240-точечные стереоокна взяты без подбора из pinned2b11bb7. Окно1,8с раз в9с; учитываются измеренная задержка донора и правый сосед для центрированных endpoints. Только будущие шаги, два prefix-теста на каждый вариант. GT не подаётся фильтру. Это не новый совместный live-прогон и не время полного метода: инференс и повторная оценка стерео здесь исключены. Параметры донора ранее выбраны на M3ED, включая поправку диспарантности; перенос на независимые записи ещё нужен. Исходные видеографики ниже показывают all/drop/late до добавления якорей.</p>'
    m=x['m3ed'];t=x['terrasentia']
    h+=f'<h3>Масштаб и форма требуют разных действий</h3><p><b>M3ED:</b> у late APE SE3 {n(m["late"]["SE3_APE_m"])}м, после диагностического глобального Sim3 {n(m["late"]["diagnostic_Sim3_APE_m"])}м. Подбор одного масштаба по GT убирает {100*m["late"]["MSE_fraction_removed_by_global_scale"]:.1f}% MSE; коэффициент {m["late"]["GT_fitted_global_scale"]:.4f}. У drop Sim3 {n(m["drop"]["diagnostic_Sim3_APE_m"])}м: небольшой выигрыш late по SE3 не сопровождается улучшением формы. Этот GT-масштаб не подаётся одометрии и не является новым онлайн-результатом.</p>'
    h+=f'<p><b>Terra:</b> drop SE3/Sim3 {n(t["drop"]["SE3_APE_m"])}/{n(t["drop"]["diagnostic_Sim3_APE_m"])}м, late {n(t["late"]["SE3_APE_m"])}/{n(t["late"]["diagnostic_Sim3_APE_m"])}м. Постоянного scale недостаточно. В шести заранее выбранных временных частях отношение сумм хорд меняется у drop от {min(p["chord_sum_ratio"] for p in t["drop"]["phases"]):.2f} до {max(p["chord_sum_ratio"] for p in t["drop"]["phases"]):.2f}; all остаётся около1. Повороты также могут вносить вклад: GT-ориентации Terra нет, а сравнение с all не заменяет её.</p>'
    h+='<table><tr><th>Terra: секунды от первой общей GT</th><th>Хорды all/GT</th><th>Drop/GT</th><th>Late/GT</th></tr>'
    for i,p in enumerate(t['all']['phases']):h+=f'<tr><td>{p["start_s"]:.0f}–{p["end_s"]:.0f}</td>'+''.join(f'<td>{t[v]["phases"][i]["chord_sum_ratio"]:.3f}</td>' for v in ('all','drop','late'))+'</tr>'
    h+='</table><p>Хорды ≈3с непересекающиеся; фактические границы — существующие GT-отметки, GT-хорда >0,5м. Это не полная длина дуги и не локальное GT-выравнивание. Временная ось видео начинается с первого кадра камеры, поэтому в JSON сохранены абсолютные timestamps и mapping.</p>'
    reset=A/'reset-pattern.json'
    if reset.exists():
        ev=json.loads(reset.read_text())['events']['drop'];groups=[]
        for event in ev:
            if not groups or event['time_since_first_common_GT_s']-groups[-1][-1]['time_since_first_common_GT_s']>10:groups.append([])
            groups[-1].append(event)
        if ev:h+=f'<p><b>Временной рисунок Terra:</b> найдено{len(groups)} группы восстановления длины хорд у разворотов: скачки отношения&gt;0,4 совпали со сменой GPS-направления движения на{min(e["GPS_travel_direction_change_deg"] for e in ev):.0f}–{max(e["GPS_travel_direction_change_deg"] for e in ev):.0f}°. Порог выбран после просмотра графика: это exploratory-корреляция, не доказательство истощения depth-факторов. История факторов по всему маршруту не сохранялась; последние depth-счётчики относятся лишь к последнему BA-окну.</p>'
    h+='<h3>Проверенная архитектурная ловушка late-depth</h3><p>Прототип требует согласия новой глубины с текущим предсказанием (&lt;3σ) и текущей исходной inverse-depth (±20%). На синтетическом примере три идеальных согласованных измерения глубины5м отвергаются, если текущая карта считает10м. При правильном текущем состоянии те же измерения проходят. Повтор BA-итерации счётчики подтверждений не увеличивает. Это доказательство возможности самоблокировки; оно не изолирует причину реальной Terra-регрессии по отдельным gate-порогам.</p>'
    h+='<p><b>Следующая проверяемая гипотеза:</b> подтверждать метрическую надёжность независимо от масштаба текущей карты — по лево-правой геометрии, окклюзиям и нескольким измерениям; включать неопределённость поз в совместное обновление. Согласие с уже смещённым состоянием не должно быть абсолютным запретом на его исправление. Нужен отдельный парный ablation self-gates при неизменных данных. Он пока не запускался; новый набор порогов по этим GT-результатам не подбирался. Fast-FoundationStereo/UniDepthV2 также не запускались.</p>'
    for c in ('m3ed','terrasentia'):
        svg=A/(c+'-temporal.svg')
        if svg.exists():
            import re
            s=svg.read_text();s=s[s.index('<svg'):].replace('<svg ','<svg data-preview-keep="true" ',1)
            s=re.sub(r'<!--.*?-->','',s,flags=re.S)
            s=re.sub(r'(?<![\w])(-?\d+\.\d{4,})',lambda m:f'{float(m.group(1)):.3f}',s)
            h+='<h3>'+c+': поездка и временные ошибки</h3>'+s
        meta=A/(c+'-video.json')
        if meta.exists():
            z=json.loads(meta.read_text());media=A/'video-published.json'
            published=json.loads(media.read_text()).get(c) if media.exists() else None
            url=published['url'] if published else f'../depth-scale-trials-20261203/diagnosis-20261204/{c}-all-drop-late.mp4'
            note='Компактное видео загружено отдельным вложением с проверкой SHA256; воспроизведение в интерфейсе не проверено. Полный исходник сохранён в результатах.' if published else 'Видеофайлы локальны/в копии результатов; загрузка медиа в Paperclip не подтверждена.'
            h+=f'<p>Синхронный MP4: <a href="{url}">{c}: поездка и ошибки all/drop/late</a>; {z["frames"]} кадров, максимальная ошибка video↔camera {1000*z["max_timestamp_mapping_error_s"]:.2f}мс. Пределы графиков фиксированы; пик ошибки после глобального выравнивания не локализует момент сбоя. Terra: GPS XY с условнымZ0, не измеренная3D-высота. '+note+'</p>'
    h+='<h3>Ресурсы: cached BA/emit, без SP/CT3-инференса</h3><table><tr><th>Датасет</th><th>Wall all/drop/late,с</th><th>Запись,с</th><th>GPU alloc/reserved late,MiB</th><th>RAM late,MiB</th><th>Вход/выданные позы</th></tr>'
    for c,r in x.items():
        z=r['late']['resources'];h+='<tr><td>'+c+'</td><td>'+'/'.join(f'{r[v]["resources"]["cached_wall_s"]:.1f}' for v in ('all','drop','late'))+f'</td><td>{z["recording_s"]:.1f}</td><td>{z["allocated_MiB"]:.1f}/{z["reserved_MiB"]:.1f}</td><td>{z["CPU_peak_RSS_MiB"]:.1f}</td><td>{z["input_frames"]}/{z["emitted_poses"]}</td></tr>'
    h+='</table><p>Только n1; из этих wall нельзя делать вывод о стабильном ускорении. Terra/drop выполнялся с чужим GPU-процессом: device-пик включает чужую память и время не изолировано. Пики allocated/reserved — внутри нашего процесса. В исходных result.json также сохранены p50/p95 кадра и device-пики всех вариантов. Время подготовки depth-карт и SP/CT3-инференса сюда не включено.</p><p>Все источники: results/depth-scale-trials-20261203/{gpu-paired.json,final-transfer-receipt.json,diagnosis-20261204/diagnosis.json,diagnosis-20261204/gate-trap-check.json}. Сбор после завершения пришлось восстановить вручную из-за потери SSH; вычисления на сервере завершились30/30 без ошибок. Выводы review:draft.</p></section>'
    return h
