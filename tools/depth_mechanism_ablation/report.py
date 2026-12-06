import html,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'
def data():return json.loads((D/'analysis.json').read_text()) if (D/'analysis.json').exists() else None
def summary():
 a=data()
 if not a:return None
 verdict=''
 for case,p in a['paired'].items():
  v=p['APE_m']
  if case=='m3ed' and all(k in v for k in ('native','range_only','geometry_first')):
   verdict+=f' M3ED: допуск глубины не улучшил APE ({v["native"]:.2f}→{v["range_only"]:.2f}/{v["geometry_first"]:.2f}м).'
  if case=='terrasentia' and all(k in v for k in ('native_s0','mono_init_s0','mono_prior_s0','mono_both_s0')):
   verdict+=' Terra seed0, native / только инициализация / только приор / оба: '+ ' / '.join(f'{v[k]:.3f}' for k in ('native_s0','mono_init_s0','mono_prior_s0','mono_both_s0'))+'м.'
 return f'Абляция механики: {a["primary_completed"]}/{a["primary_expected"]} основных полных проходов; всего {len(a["runs"])} full, {a["smokes"]} smoke.'+verdict+' '+('Очередь завершена.' if a['stage_complete'] else 'Очередь выполняется.')
def section():
 a=data()
 if not a:return ''
 h='<style>table{display:block;max-width:100%;overflow-x:auto}svg{max-width:100%;height:auto}img{max-width:100%;height:auto}</style><section id="depth-mechanism-ablation-20261205"><h2>Проверка механики: что именно даёт выигрыш</h2><p><b>'+html.escape(summary())+'</b></p>'
 h+='<p>Только существующая GPU, SP/CT3 из неизменного кеша, акселерометр выключен. NN-варианты выполняют свежий UniDepth. Глобальный и cache-initial seed0 сохраняются; численная инициализация BA0/1 меняется отдельно. Каждому полному проходу предшествует12-секундный smoke. Сначала семь основных вариантов, затем полный повтор Terra на seed1 при достаточном времени.</p>'
 h+='<p>Terra: native=(I0,P0), mono_init=(I1,P0), mono_prior=(I0,P1), mono_both=(I1,P1). I означает прямое присваивание NN-ρ новой точке, P — сохраняющийся NN birth-prior. Native ZED-приоры и последующие target-depth остаются. В prior-only действует исходное правило инициализации из прошлого состояния; приор может влиять на будущую медиану через BA. Это прямые вмешательства, а не устранение всех косвенных зависимостей.</p>'
 h+='<p>Проверен исходный порядок: сначала случайная/медианная глубина, затем наше присваивание, затем init_motion, который меняет только позы. NN-инициализация не перезаписывается вызовом исходной функции. <a href="../depth-mechanism-ablation-20261205/initialization-source-audit.json">Фрагменты и SHA исходника</a>.</p>'
 h+='<p>M3ED: native фильтрует исходный Z перед+1,5px; range_only расширяет исходную границу до прообраза конечного диапазона, сохраняя формулы raw-edge/support; geometry_first сначала корректирует Z и затем применяет range/edge/support. Во всех общих принятых пикселях ρ и precision совпадают точно. Изменение набора соседей также может менять raw-edge/support в range_only.</p>'
 h+='<p>Исходный верхний предел raw-Z соответствует диспаратности больше2px; расширенный — больше0,5px. Это проверка альтернативного допуска, а не доказанная ошибка исходного фильтра: малые диспаратности менее надёжны. Поправка+1,5px одинакова у всех вариантов; повторного подбора по GT нет.</p>'
 figure=D/'interventions.svg'
 if figure.exists():
  svg=figure.read_text();svg=svg[svg.index('<svg'):];h+=svg.replace('<svg ','<svg style="max-width:1100px;width:100%;height:auto" ',1)
 if a['input_audit']:
  q=a['input_audit'];h+=f'<p>CPU-аудит: {q["frames"]} равномерных кадров, {q["points"]} SP-запросов, исходные данные не изменены.</p><table><tr><th>Геометрия</th><th>Принято</th><th>Добавлено к native</th><th>Потеряно из native</th></tr>'
  for name,r in q['variants'].items():h+=f'<tr><td>{name}</td><td>{r["accepted"]}</td><td>{r["restored"]}</td><td>{r["lost"]}</td></tr>'
  h+='</table><p>Это диагностика входов, а не полная APE. Большее число глубин не гарантирует меньшую ошибку траектории.</p>'
 h+='<table><tr><th>Маршрут / вариант</th><th>APE на общей GT,м</th><th>Общие GT</th><th>GT нативные / всего</th><th>Позы / входы</th><th>Обработка / запись,с</th><th>GPU alloc / own / device,MiB</th></tr>'
 for r in a['runs']:
  h+=f'<tr><td><a href="https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{r["task_id"]}/output/log">{r["case"]}/{r["variant"]}</a></td><td>{r["APE_common_m"]:.4f}</td><td>{r["GT_common"]}</td><td>{r["GT_native"]}/{r["GT_total"]}</td><td>{r["emitted_frames"]}/{r["input_frames"]}</td><td>{r["wall_s"]:.1f}/{r["recording_s"]:.1f}</td><td>{r["allocated_MiB"]:.0f}/{r["own_GPU_MiB"] or 0:.0f}/{r["device_MiB"] or 0:.0f}{" · другие процессы" if r["contention"] else ""}</td></tr>'
 h+='</table><p>Одна общая временная поддержка по каждому маршруту, включая все завершённые варианты и seed; одно SE(3), масштаб1. Все входные кадры обработаны; стартовые интервалы без поз показаны покрытием. Для Terra GPS-оценка предполагает нулевую высоту.</p>'
 figure=D/'trajectory-diagnostics.svg'
 if figure.exists():
  svg=figure.read_text();svg=svg[svg.index('<svg'):];h+='<details><summary>Траектории и ошибка во времени, seed0</summary>'+svg.replace('<svg ','<svg style="max-width:1200px;width:100%;height:auto" ',1)+'<p>Для временного графика сохраняется одно выравнивание на весь маршрут. Поэтому ошибка начала зависит от глобального совмещения; график не является ошибкой накопления от точно известной стартовой позы или отдельной оценкой каждого префикса. X/Y — оси reference; их физическая горизонтальность не установлена. <a href="../depth-mechanism-ablation-20261205/temporal-diagnostic.json">RMSE по четырём временным четвертям</a>.</p></details>'
 for case,pair in a['paired'].items():
  v=pair['APE_m']
  if case=='m3ed' and 'native' in v and any(name in v for name in ('range_only','geometry_first')):
   h+='<p><b>M3ED — изменение относительно повторённого native-контроля:</b> '
   h+='; '.join(f'{name}: {v[name]:.4f}м ({100*(v[name]/v["native"]-1):+.1f}%)' for name in ('range_only','geometry_first') if name in v)+'.</p>'
  if case=='terrasentia':
   h+='<table><tr><th>Seed</th><th>Native I0P0</th><th>Только I1P0</th><th>Только I0P1</th><th>Оба I1P1</th></tr>'
   for seed in (0,1):
    keys=[f'{f}_s{seed}' for f in ('native','mono_init','mono_prior','mono_both')]
    if not any(k in v for k in keys):continue
    h+=f'<tr><td>{seed}</td>'+''.join(f'<td>{v[k]:.4f}м</td>' if k in v else '<td>ещё нет полного результата</td>' for k in keys)+'</tr>'
   h+='</table><p>Первое сравнение — прямое присваивание при P0; второе — добавление приора при I0. Различие эффекта одного переключателя при разных состояниях другого показывает взаимодействие механизмов. Это сравнение выходной метрики, не линейное распределение причин физического дрейфа.</p>'
   for seed in (0,1):
    keys=[f'{f}_s{seed}' for f in ('native','mono_init','mono_prior','mono_both')]
    if not all(k in v for k in keys):continue
    native,initial,prior,both=(v[k] for k in keys)
    h+=f'<p>Seed{seed}: инициализация без приора меняет APE на {initial-native:+.4f}м; добавление приора без прямого NN-присваивания — на {prior-native:+.4f}м. После включения приора эффект прямого NN-присваивания {both-prior:+.4f}м. Полный выигрыш обоих переключателей относительно native {100*(1-both/native):.1f}%. Знак минус означает улучшение. Это эффект конкретного вмешательства в данном запуске, не доля физической ошибки.</p>'
   h+='<details><summary>Почему приор может влиять на масштаб сильнее стартовой глубины</summary><p>Инициализация задаёт только начальное значение обратной глубины ρ. Следующие шаги BA свободно меняют его. Приор сохраняет дополнительную стоимость w·(ρ−ρ̂)², пока точка участвует в графе. Изменение масштаба меняет ρ и потому получает штраф. Это создаёт метрическую опору для точек, у которых нет native birth-depth.</p><p>Абляция проверяет необходимость прямого присваивания и сохранённого ограничения в этой реализации; она не доказывает физическую точность нейросетевой глубины. Во всех трёх NN-вариантах вычисляется один и тот же свежий прогноз, поэтому отключение присваивания само по себе не экономит NN-инференс. Следующая отдельная проверка — делать такие прогнозы реже и измерить потерю точности вместе с полным временем SP/CT3-конвейера.</p></details>'
 information=D/'prior-information.json'
 if information.exists():
  for variant,q in json.loads(information.read_text()).items():
   n=q['native'];p=q['neural']
   h+=f'<details><summary>{variant}: реальные глубины и сила дополнительных birth-приоров</summary><p>Native: {n["points"]} точек ({100*n["coverage"]:.2f}% запросов), медиана глубины {n["depth_m_quantiles"][1]:.3f}м. NN: {p["points"]} дополнительных точек ({100*p["coverage"]:.2f}%), медиана {p["depth_m_quantiles"][1]:.3f}м. Номинальная относительная σ медианно {100*n["relative_sigma_quantiles"][1]:.2f}% у native против {100*p["relative_sigma_quantiles"][1]:.1f}% у NN.</p><p>Хотя дополнительных точек много, их доля в сумме диагональных w·ρ² для birth-приоров всего {100*q["neural_fraction_of_total_nominal_diagonal_logscale_curvature"]:.2f}%. Это показывает слабость назначенных весов, а не процент вклада в точность. Такие ограничения распределены по ранее не привязанным к глубине точкам; их роль нельзя оценивать только общей суммой весов.</p><p>w·ρ² — номинальная диагональная чувствительность к общему log-scale при рождении, без маргинализации, робастных весов, корреляций и native target-depth. Она не является информацией полного графа. Обе σ — предположения модели шума, а не проверенная фактическая погрешность. <a href="../depth-mechanism-ablation-20261205/prior-information.json">Расчёт из сохранённых пакетов</a>.</p></details>'
 if a['runs']:
  h+='<details open><summary>Диагностика масштаба и компонент ошибки</summary><table><tr><th>Вариант</th><th>RMSE по reference X/Y,м</th><th>RMSE по reference Z,м</th><th>Oracle scale</th><th>APE с oracle scale,м</th><th>Native target-строк в окне,медиана</th></tr>'
  for r in a['runs']:
   q=r['diagnostic'];native=r.get('native_target_rows_median');h+=f'<tr><td>{r["case"]}/{r["variant"]}</td><td>{q["RMSE_reference_XY_m"]:.4f}</td><td>{q["RMSE_reference_Z_m"]:.4f}</td><td>{q["scale_oracle_diagnostic"]:.4f}</td><td>{q["APE_Sim3_diagnostic_m"]:.4f}</td><td>{native if native is not None else "—"}</td></tr>'
  h+='</table><p>Основная APE выше сохраняет масштаб1. Oracle scale / Sim(3) — только диагностическая подгонка по GT после прохода; методу она не передаётся. Компоненты X/Y/Z вычислены после того же глобального SE(3), что и основная APE. Ось Z не объявляется физической вертикалью; для Terra она относится к reference с принятой нулевой высотой, не к измеренному профилю высоты. Число target-строк — состояние последнего BA на кадр, не количество независимых измерений. Одинаковый native-depth вход может дать разное число активных факторов из-за изменения оцениваемой геометрии.</p></details>'
 historical=D/'historical-diagnostic.json'
 if historical.exists():
  q=json.loads(historical.read_text());base=q['runs']['all'];nn=q['runs']['mono_raw']
  h+=f'<details><summary>Как выглядел исходный выигрыш Terra до новых абляций</summary><p>На тех же {q["GT"]} GPS исходные all→mono_raw: RMSE в referenceX/Y {base["RMSE_reference_XY_m"]:.4f}→{nn["RMSE_reference_XY_m"]:.4f}м, по referenceZ {base["RMSE_reference_Z_m"]:.4f}→{nn["RMSE_reference_Z_m"]:.4f}м. На X/Y приходится {100*q["reference_XY_share_of_MSE_reduction"]:.1f}% снижения MSE; выигрыш не сводится к условной нулевой высоте.</p><p>Oracle scale меняется {base["scale_oracle_diagnostic"]:.4f}→{nn["scale_oracle_diagnostic"]:.4f}; после разрешения GT-подгонки масштаба остаточная APE {base["APE_Sim3_diagnostic_m"]:.4f}→{nn["APE_Sim3_diagnostic_m"]:.4f}м. Это согласуется с существенной ролью масштаба в исходном улучшении. Такая диагностическая подгонка не доказывает отдельно роль NN-инициализации или NN-приора; для этого выполняется новая факторная серия. <a href="../depth-mechanism-ablation-20261205/historical-diagnostic.json">Исходные файлы и расчёт</a>.</p></details>'
 h+='<details><summary>Покадровое время, резерв GPU и RAM</summary><table><tr><th>Вариант</th><th>p50 / p95,мс</th><th>Обработка / запись</th><th>reserved,MiB</th><th>RAM,MiB</th><th>Birth-prior / запросы</th></tr>'
 for r in a['runs']:h+=f'<tr><td>{r["case"]}/{r["variant"]}</td><td>{1000*r["p50_s"]:.1f}/{1000*r["p95_s"]:.1f}</td><td>{r["wall_s"]/r["recording_s"]:.2f}×</td><td>{r["reserved_MiB"]:.0f}</td><td>{r["RAM_MiB"]:.0f}</td><td>{r["birth_points"]}/{r["valid_queries"]}</td></tr>'
 h+='</table><p>Init-only присваивает NN-ρ, но не добавляет NN prior: эти два покрытия различаются. Квантили исключают первые40кадров; общий таймер включает запуск, чтение и инструментирование. GPU own/device снимаются по NVML, alloc/reserved — PyTorch. GT-оценка и загрузка артефактов идут после таймера. Повторный SP/CT3-инференс исключён; свежая NN-глубина включена. Это фактические расходы единичных проходов с аудитом; серия не является повторённым замером ускорения и не доказывает производительность полного онлайн SP/CT3-конвейера.</p></details>'
 h+=f'<p>Независимо проверено полных потоков: {len(a["checks"])}. Проверяются времена доступных camera/IMU данных, quaternion, повторная APE, нулевые tracker_calls, факторные снимки и равенство предсказанных NN birth-пакетов между вариантами. Проверок пар NN-пакетов: {len(a["packet_checks"])}.</p>'
 audit=D/'clearml-audit.json'
 if audit.exists():
  q=json.loads(audit.read_text());h+=f'<p>ClearML: отдельно прочитаны серверные статусы и хеши артефактов всех {q["attempts"]} попыток ({q["fulls"]} полных, {q["smokes"]} smoke). Метрики и setup совпадают с оригинальными файлами. Лимит scalar-events сервиса исчерпан; точные числа доступны в JSON-артефактах каждого job. <a href="../depth-mechanism-ablation-20261205/clearml-audit.json">Проверка загрузки</a>.</p>'
 if a['errors']:h+='<p>Сохранены технические ошибки попыток: '+', '.join(html.escape(p) for p in a['errors'])+'. Полная APE из незавершённых траекторий не назначается.</p>'
 h+='<p>n=1 на вариант/seed; повтор seed1 — чувствительность на том же маршруте. Четыре APE не дают линейного разложения физической ошибки по причинам: оценивается результат каждого вмешательства. <a href="../depth-mechanism-ablation-20261205/analysis.json">Данные и проверки</a>; source/setup в KG mechanism-* и per-job ClearML. Выводы review:draft.</p></section>'
 return h
