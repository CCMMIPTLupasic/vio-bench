"""New iteration in the existing report; observations and claims stay separate."""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205'
def data():return json.loads((D/'analysis.json').read_text()) if (D/'analysis.json').exists() else None
def summary():
 a=data()
 if not a:return None
 s=f'M3ED sparse stereo: {len(a["runs"])}/4 полных, {a["smokes"]}/4 smoke. '+('Серия завершена.' if a['stage_complete'] else 'Серия выполняется.')
 if 'common_sgbm' in a['paired'] and 'common_sparse' in a['paired']:s+=f' На общей поддержке SGBM {a["paired"]["common_sgbm"]["APE_m"]:.2f}м, новая глубина {a["paired"]["common_sparse"]["APE_m"]:.2f}м.'
 if (D/'scale-diagnostic.json').exists():
  q=json.loads((D/'scale-diagnostic.json').read_text())['replays'];s+=f' Архивный causal replay: первый фиксированный gain {q["first_proposal"]["APE_m"]:.3f}м против dynamic {q["dynamic"]["APE_m"]:.3f}м, n1.'
 return s
def section():
 a=data()
 if not a:return ''
 h='<section id="m3ed-sparse-stereo-20261205"><h2>05.12: M3ED — стереоглубина на тех же треках</h2><p><b>'+summary()+'</b></p>'
 h+='<p>Только левая/правая камеры и gyro-heading; акселерометр выключен. Нейросети глубины не используются, SP/CT3 из прежнего кеша. Один matcher: ZNCC, уникальность и субпиксельный пик, затем обратный right→left cycle≤1px. σ disparity0,5px и поправка+1,5px фиксированы до проверки, по GT не подбирались. Это не новый тест исправления калибровки.</p>'
 h+='<p>native — воспроизведение контроля; common_sgbm — исходная глубина на пересечении допустимости; common_sparse — новая глубина на том же пересечении с прежней precision; sparse_fill — также новые допустимые наблюдения там, где исходной глубины нет. Формат depth-фактора, кеш 2D-треков и граф прежние. Время включает живой sparse matching; native также читает обе камеры для проверки соответствия изображений, но не сопоставляет точки.</p>'
 if a['CPU']:
  c=a['CPU'];n=c['paired_GT']['native'];s=c['paired_GT']['sparse'];h+=f'<p><b>CPU-диагностика:</b> {n["observations"]} одинаковых quality-GT наблюдений: median|Z/Zref−1| SGBM {100*n["median_abs_relative"]:.2f}%, sparse {100*s["median_abs_relative"]:.2f}%; medianZ/Zref {n["median_ratio"]:.4f}/{s["median_ratio"]:.4f}. Новый источник пока не показал лучшую точность на этой поддержке. Он расширяет покрытие; влияние на траекторию проверяется отдельно. Reference — выбранная GT+CT3-триангуляция, не LiDAR. Окно CT3 в offline-пробнике доступно только к его концу. CPU wall {c["CPU_total_s"]:.2f}с. <a href="https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{c["task_id"]}/output/log">CPU ClearML</a>.</p>'
 h+='<table><tr><th>Вариант</th><th>APE common,м</th><th>GT</th><th>Позы/кадры</th><th>Обработка/запись,с</th><th>p50/p95,мс</th><th>GPU alloc/reserved/own/device,MiB</th><th>RAM,MiB</th></tr>'
 for r in a['runs']:
  h+=f'<tr><td><a href="https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{r["task_id"]}/output/log">{r["variant"]}</a></td><td>{r["APE_m"]:.4f}</td><td>{r["GT_common"]}/{r["GT_total"]}</td><td>{r["emitted"]}/{r["frames"]}</td><td>{r["wall_s"]:.1f}/{r["recording_s"]:.1f}</td><td>{1000*r["p50_s"]:.1f}/{1000*r["p95_s"]:.1f}</td><td>{r["allocated_MiB"]:.0f}/{r["reserved_MiB"]:.0f}/{r["own_GPU_MiB"] or 0:.0f}/{r["device_MiB"] or 0:.0f}</td><td>{r["RAM_MiB"]:.0f}</td></tr>'
 h+='</table><p>Одна общая GT-поддержка всех завершённых вариантов; одно SE(3), масштаб1. Все входные кадры обработаны, startup без поз отражён покрытием. Квантили после первых40кадров; общий таймер включает запуск, чтение, проверку изображений и аудит, исключает GT-оценку/загрузку артефактов. Это время с кешем SP/CT3, не полный онлайн-inference конвейер.</p>'
 if any(r['contention'] for r in a['runs']):h+='<p><b>Нагрузка GPU разделялась с другим процессом.</b> own — память нашего процесса; device — вся занятая память GPU, включая чужую. Времена этой серии показывают фактическую длительность при совместной нагрузке и не доказывают ускорение или замедление алгоритма между вариантами.</p>'
 figure=D/'comparison.svg'
 if figure.exists():
  svg=figure.read_text();h+=svg[svg.index('<svg'):].replace('<svg ','<svg style="max-width:1400px;width:100%;height:auto" ',1)
 v=a['paired']
 if 'common_sgbm' in v and 'common_sparse' in v:
  x=v['common_sgbm']['APE_m'];y=v['common_sparse']['APE_m'];h+=f'<p><b>Парный эффект источника:</b> {x:.4f}→{y:.4f}м ({100*(y/x-1):+.1f}%). Положительное изменение означает рост ошибки. Покрытие birth-приоров проверяется отдельно от зависящих от состояния робастных весов.</p>'
 if a['common_audit']:h+='<details><summary>Проверка общей поддержки</summary><pre>'+json.dumps(a['common_audit'],ensure_ascii=False,indent=2)+'</pre></details>'
 if a['runs']:
  h+='<details><summary>Масштаб и нагрузка sparse-сэмплера</summary><table><tr><th>Вариант</th><th>Oracle scale</th><th>Sim3 diagnostic,м</th><th>Pixel computations</th><th>Время helper,с</th><th>Чужой GPU compute</th></tr>'
  for r in a['runs']:h+=f'<tr><td>{r["variant"]}</td><td>{r["oracle_scale"]:.5f}</td><td>{r["Sim3_diagnostic_m"]:.4f}</td><td>{r["stereo"]["unique_pixel_computations"]}</td><td>{r["stereo"]["total_helper_s"]:.2f}</td><td>{r["contention"]}</td></tr>'
  h+='</table><p>Oracle scale и Sim3 используются только после прохода для диагностики; методу не передаются. Кеш ограничен32кадрами; повторный расчёт после eviction учитывается снова. Счётчик requests не равен числу независимых факторов.</p></details>'
 if a['errors']:h+='<p>Сохранены ошибки попыток: '+', '.join(a['errors'])+'. Из неполной траектории полная APE не назначается.</p>'
 if any('/native_r1/' in r['source'] for r in a['runs']):h+='<p>Техническая ошибка первого native-smoke устранена: добавлен отсутствующий pure_visual_observer. Повтор native_r1 сохранён отдельно; численный алгоритм контроля не менялся.</p>'
 scale=D/'scale-diagnostic.json'
 if scale.exists():
  q=json.loads(scale.read_text());h+='<h3 id="m3ed-scale-time-diagnostic-20261205">Масштаб во времени: нужно ли его постоянно менять?</h3><p>Здесь разделены три величины: постоянная калибровка камер; коэффициент выходной коррекции из редких стереоокон; и диагностическое отношение GT chord / estimated chord. В четырёх новых графовых вариантах отдельного выходного gain нет — он равен1. Диагностический локальный масштаб не является параметром метода.</p><table><tr><th>Replay архивного live_all</th><th>Фиксация после,с</th><th>Фиксированный gain</th><th>APE,м</th></tr>'
  for name,r in q['replays'].items():
   when='—' if r['freeze_time_s'] is None else f'{r["freeze_time_s"]:.2f}';gain='—' if r['frozen_gain'] is None else f'{r["frozen_gain"]:.6f}';h+=f'<tr><td>{name}</td><td>{when}</td><td>{gain}</td><td>{r["APE_m"]:.4f}</td></tr>'
  h+='</table><p>В таблице и CSV — секунды от начала исходной записи. На графиках время отсчитывается от первой опубликованной позы (4,08с записи). Freeze-after1/3/5 сохраняют исходное поведение сглаженного контроллера до указанного обновления, затем запрещают все последующие изменения. First_proposal — отдельный exploratory-вариант после первых результатов: напрямую принять первую стереооценку, без медленного log-сглаживания. Коэффициенты получены только из прошлых стереоданных, не подогнаны по GT. Старые опубликованные позы не переписываются.</p>'
  raw=q['replays']['raw'];dynamic=q['replays']['dynamic'];fixed=q['replays']['freeze_after5'];first=q['replays']['first_proposal']
  h+=f'<p><b>На этом одном M3ED постоянные поздние подстройки не обязательны:</b> фиксация после {fixed["freeze_time_s"]:.2f}с даёт {fixed["APE_m"]:.4f}м против {dynamic["APE_m"]:.4f}м у динамики. Первая прямая оценка {first["frozen_gain"]:.6f}, доступная после {first["freeze_time_s"]:.2f}с, даёт {first["APE_m"]:.4f}м. Для ориентира: постоянный oracle-scale по всей GT дал бы {raw["Sim3_diagnostic_m"]:.4f}м, но это запрещённая методу диагностическая подгонка.</p>'
  figure=D/'scale-diagnostic.svg'
  if figure.exists():
   svg=figure.read_text();h+=svg[svg.index('<svg'):].replace('<svg ','<svg style="max-width:1200px;width:100%;height:auto" ',1)
  h+='<p>Это CPU-replay архивных raw-поз и причинных стереообновлений, не новый live GPU-прогон. Динамическая траектория воспроизведена с допуском2e−5м, её APE независимо совпала с архивной; во всех вариантах те же1191GT, одно SE(3), scale1. Локальные окна3с без перекрытия; GT chord≥1м и estimated chord≥0,1м, стационарные/вырожденные окна исключены. Все допустимые значения сохраняются в <a href="../m3ed-sparse-stereo-20261205/scale-windows.csv">CSV</a>; <a href="../m3ed-sparse-stereo-20261205/scale-diagnostic.json">replay и источники</a>. Один маршрут и выбранные префиксы не задают универсального правила инициализации.</p><details><summary>Почему фиксированная калибровка всё же может давать меняющийся локальный масштаб</summary><p>В графе глубины и перемещения переоцениваются по меняющемуся набору точек, и их ошибки могут дрейфовать. Слабый параллакс, неверная ассоциация или смещённая depth-опора влияют на разные участки неодинаково. Это не означает, что физическая стереобаза меняется.</p><p>Также постоянная ошибка disparity не равна постоянной мультипликативной ошибке глубины: Z=fB/d, поэтому одна и та же добавка к d даёт разную относительную ошибку на близких и дальних точках. При смене состава сцены может меняться эффективная ошибка движения. Это возможный механизм, не установленная причина M3ED. Правильнее исправлять измерение и оценивать неопределённость, чем считать непрерывную подстройку обязательной. Результат freeze-replay поддерживает более простой вариант фиксированной инициализации для последующей независимой проверки.</p></details>'
 h+='<p>n=1 на вариант; исходные результаты не перезаписываются. Проверены неизменный cache seed0, нулевые tracker_calls, временные границы camera/gyro и запросов stereo, quaternions и независимая APE. <a href="../m3ed-sparse-stereo-20261205/analysis.json">Результаты/проверки</a>; <a href="../m3ed-sparse-stereo-20261205/prepared.json">Сетапы и source SHA</a>. Выводы review:draft. Долгоживущий landmark bank в эту изолированную серию не добавлялся.</p></section>'
 return h
