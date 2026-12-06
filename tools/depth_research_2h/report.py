"""Renewed-stage section, same topic; numbers from verified completed artifacts."""
import html,json,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'
def data():return json.loads((D/'analysis.json').read_text()) if (D/'analysis.json').exists() else None
def summary():
 a=data()
 if not a:return None
 end=a['source_stage_complete'];state='Завершена основная очередь' if end else 'Идёт'
 gains=[r for r in a.get('policy_comparison',[]) if r['family']=='point_budget' and r['case'] in ('park','garden')]
 verdict='; '.join(f'{r["case"]}: {r["previous_best_m"]:.3f} → {r["APE_m"]:.3f} м' for r in gains)
 return f'Ограничение повторных depth-факторов помогло: {verdict}. Единой лучшей настройки для всех маршрутов пока нет. {state}: Park/Garden {a["primary_completed"]}/{a["primary_expected"]}; всего {len(a["full_results"])} новых full. Парных инициализаций Terra: {len(a["sensitivity"])} включая исходную seed0. SP/CT3 из кеша, gyro-heading, акселерометр выключен; одно SE(3), масштаб 1.'

def comparison_chart(rows):
 if not rows:return ''
 families=('metric_consensus','point_budget','birth_only');colors=('#2889bb','#258875','#9670c2')
 ordered=[r for c in ('m3ed','terrasentia','rosario','park','garden') for f in families for r in rows if r['case']==c and r['family']==f]
 left,width,top,step=250,520,75,29
 x=lambda ratio:left+width*(math.log2(ratio)+1)/5.2
 h=f'<svg viewBox="0 0 900 {top+step*len(ordered)+65}" role="img" aria-label="Отношение APE к исходному all на пяти маршрутах; меньше единицы лучше" style="width:100%;max-width:1000px;background:#fff;color:#24323d">'
 h+='<text x="20" y="25" font-size="19" fill="#24323d">Единого улучшения на всех маршрутах нет</text><text x="20" y="47" font-size="12" fill="#526471">Отношение APE к all; слева лучше, справа хуже. Шкала логарифмическая, SE(3), масштаб 1.</text>'
 for ratio in (.5,1,2,4,8,16):
  xx=x(ratio);h+=f'<line x1="{xx}" x2="{xx}" y1="65" y2="{top+step*len(ordered)}" stroke="#d7dee2"/><text x="{xx}" y="{top+step*len(ordered)+24}" text-anchor="middle" font-size="12" fill="#526471">{ratio:g}×</text>'
 for i,r in enumerate(ordered):
  y=top+step*i+10;color=colors[families.index(r['family'])];xx=x(r['ratio_to_baseline']);base=x(1)
  h+=f'<text x="12" y="{y+4}" font-size="12" fill="#24323d">{r["case"]} · {r["family"]}</text><line x1="{base}" x2="{xx}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="4"/><circle cx="{xx}" cy="{y}" r="5" fill="{color}"/><text x="850" y="{y+4}" text-anchor="end" font-size="12" fill="#24323d">{r["APE_m"]:.3f} м</text>'
 return h+'</svg>'
def section():
 a=data()
 if not a:return ''
 h='<section id="depth-research-2h-20261205"><h2>Продолжение: ещё два часа</h2><p><b>'+html.escape(summary())+'</b></p>'
 import importlib.util
 spec=importlib.util.spec_from_file_location('depth_help_mechanisms',R/'tools/depth_research_2h/mechanisms.py');mechanisms=importlib.util.module_from_spec(spec);spec.loader.exec_module(mechanisms)
 h+=mechanisms.section()
 h+='<p>Основная шестёрка Park/Garden: metric_consensus, point_budget, birth_only. После неё — контроль и слабое нейрозаполнение birth-depth на Terra с другой инициализацией неизвестной глубины; число завершённых пар показано ниже. Global/frontend seed остаётся0, чтобы не менять контракт сохранённых наблюдений; изменяется только численная инициализация BA. Модели, геометрия, правила фильтрации и оценка прежние. Это чувствительность на одном маршруте, не новые независимые датасеты.</p>'
 h+='<p><b>Что меняют варианты.</b> point_budget делит precision повторных target-depth измерений каждой точки на их число в текущем BA-окне, сохраняя исходный birth-prior. birth_only использует глубину при рождении, без последующих depth-факторов. metric_consensus допускает последующую глубину по согласованности независимых стереоизмерений с метрическим перемещением при имеющихся BA-поворотах.</p>'
 h+=comparison_chart(a.get('policy_comparison',[]))
 if a.get('policy_comparison'):
  h+='<table><tr><th>Маршрут / вариант</th><th>all, м</th><th>Лучший прежний all/drop/late, м</th><th>Новая APE, м</th><th>К прежнему лучшему</th><th>Общие GT</th></tr>'
  for r in a['policy_comparison']:
   if r['case'] in ('park','garden'):
    h+=f'<tr><td>{r["case"]}/{r["family"]}</td><td>{r["baseline_m"]:.3f}</td><td>{r["previous_best_m"]:.3f}</td><td>{r["APE_m"]:.3f}</td><td>{100*(r["ratio_to_previous_best"]-1):+.1f}%</td><td>{r["GT"]}</td></tr>'
  h+='</table><p>Это n=1 для каждого нового варианта. Снижение ошибки на Park/Garden не переносится автоматически на M3ED: ослабление глубины также может убирать полезную метрическую опору. Оптимальный вариант нельзя выбирать по GT каждого тестового маршрута и выдавать за единую настройку.</p>'
 figure=D/'park-garden-trajectories.svg'
 if figure.exists():
  drawing=figure.read_text();drawing=drawing[drawing.index('<svg'):]
  h+=drawing.replace('<svg ','<svg style="max-width:1100px;width:100%;height:auto" ',1)
  h+='<p>Проекция траекторий на X/Y системы координат GT; физическая вертикаль этим рисунком не определяется. APE считается в 3D. Для каждой кривой одно SE(3) на всей общей поддержке, масштаб 1; график прорежен только для отображения.</p>'
 h+='<table><tr><th>Маршрут / вариант</th><th>APE,м</th><th>GT использовано / всего</th><th>Позы / входы</th><th>Обработка / запись,с</th><th>GPU alloc / own / device,MiB</th></tr>'
 for r in a['full_results']:
  h+=f'<tr><td><a href="https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{r["task_id"]}/output/log">{r["case"]}/{r["variant"]}</a></td><td>{r["APE_native_m"]:.3f}</td><td>{r["GT_native"]}/{r["GT_total"]}</td><td>{r["emitted_frames"]}/{r["input_frames"]}</td><td>{r["wall_s"]:.1f}/{r["recording_s"]:.1f}</td><td>{r["allocated_MiB"]:.0f}/{r["own_GPU_MiB"] or 0:.0f}/{r["device_MiB"] or 0:.0f}{" (другие GPU-процессы)" if r["contention"] else ""}</td></tr>'
 h+='</table><p>Полная общая матрица ниже пересчитывается на единой GT-поддержке, включая архивные контроли. В таблице этого этапа показаны нативные полные оценки и фактическое покрытие; незавершённые попытки не получают полную APE.</p>'
 h+='<p>Время — весь процесс получения траектории с запуском и чтением входов; отдельная GT-оценка и загрузка артефактов идут после таймера. SP/CT3 уже сохранены в кеше, поэтому их инференс сюда не входит; свежий UniDepth входит. GPU alloc — пик активных тензоров PyTorch; own — вся память процесса по NVML, включая CUDA-контекст и резерв; device — весь адаптер с другими процессами. Пики NVML снимаются с шагом около0,25с. Отдельные reserved, RAM и p50/p95 сохранены в analysis.json.</p>'
 h+='<details><summary>Покадровое время, резерв GPU и RAM</summary><table><tr><th>Маршрут / вариант</th><th>p50 / p95,мс</th><th>Обработка / длительность</th><th>GPU reserved,MiB</th><th>RAM процесса,MiB</th></tr>'
 for r in a['full_results']:h+=f'<tr><td>{r["case"]}/{r["variant"]}</td><td>{1000*r["p50_s"]:.1f}/{1000*r["p95_s"]:.1f}</td><td>{r["wall_s"]/r["recording_s"]:.2f}×</td><td>{r["reserved_MiB"]:.0f}</td><td>{r["RAM_MiB"]:.0f}</td></tr>'
 h+='</table><p>Покадровые квантили исключают первые40кадров; общий таймер включает запуск. Измерения по одному проходу, без заявления об ускорении при различной внешней нагрузке.</p></details>'
 if a['sensitivity']:
  h+='<h3>Terra: парная чувствительность к инициализации</h3><table><tr><th>Seed</th><th>Контроль,м</th><th>Слабый neural birth,м</th><th>Изменение APE</th><th>Общие GPS</th></tr>'
  for r in a['sensitivity']:h+=f'<tr><td>{r["seed"]}</td><td>{r["baseline_APE_m"]:.4f}</td><td>{r["neural_APE_m"]:.4f}</td><td>{100*r["relative_reduction"]:+.1f}%</td><td>{r["GT"]}</td></tr>'
  h+='</table><p>Плюс означает снижение APE. Все показанные пары пересчитаны на одной временной поддержке; seed0 — исходные завершённые прогоны, ненулевые seed — дополнительные. Нельзя выбирать лучшую инициализацию по GT и выдавать её за типичную. Время/память всех новых Terra-проходов сохранены в analysis.json.</p>'
  if a.get('retry_complete') and 2 not in [r['seed'] for r in a['sensitivity']]:h+='<p>Завершены пары seed0 и seed1. Исправленная пара seed2 не допущена по оставшемуся времени: требуется полный контроль и полный нейропроход. Частичные траектории не подменяют эту проверку.</p>'
 if a['errors']:
  h+=f'<p><b>Технические попытки с ошибкой: {len(a["errors"])}.</b> Первые четыре Terra smoke остановились до прохода: кеш содержит также поле initial_depth_seed. Исправленные попытки *_retry сохраняют оба исходных seed в строгом контракте кеша и отдельно задают только численный seed BA в сгенерированном entry. Контракт не ослаблен, манифесты и предсказания не изменены. Исходные ошибки сохранены в KG/ClearML. Эти остановки не считаются результатом метода.</p>'
 if a['missing']:h+='<p>Осталось в основной шестёрке: '+', '.join(html.escape(r['case']+'/'+r['variant']) for r in a['missing'])+'.</p>'
 far=[r for r in a['full_results'] if r['variant']=='far_init']
 if far:
  r=far[0];base=next(v['baseline_m'] for v in a['policy_comparison'] if v['case']=='m3ed');h+=f'<p><b>M3ED: дальняя инициализация без нового depth-prior — APE {r["APE_native_m"]:.3f} м против {base:.3f} м у all.</b> Меняется только стартовая обратная глубина точек без birth-depth: 10⁻³, штатный нижний предел решателя. Это конечное приближение дальних точек, а не строгие landmarks на бесконечности. Валидные стереоприоры и все веса факторов сохранены. Заметного улучшения в n=1 нет: одной стартовой глубины недостаточно. Обработка {r["wall_s"]:.1f} с / запись {r["recording_s"]:.1f} с; собственная GPU-память {r["own_GPU_MiB"] or 0:.0f} MiB.</p>'
 elif a.get('optional_complete'):h+='<p>Дополнительная проверка дальних точек: '+html.escape(a['optional_complete']['status'])+'. Новая APE не получена.</p>'
 checks=D/'independent-validation.json'
 if checks.exists():
  v=json.loads(checks.read_text());h+=f'<p>Независимо проверены {v["checked_fulls"]} полных выходов: число и порядок входных кадров, границы использованных camera/IMU timestamps, конечность поз и нормы quaternion, нулевой повторный вызов трекера, APE заново из сохранённых пар позиций. Это проверка артефактов и логируемых причинных границ, не формальное доказательство всех внутренних зависимостей. <a href="../depth-research-2h-20261205/independent-validation.json">Результаты проверки</a>.</p>'
 premise=D/'promotion-premise.json';proxy=D/'promotion-proxy.json'
 gate_rows=[json.loads(path.read_text()) for path in sorted((D/'gpu/missing-reasons').glob('*/result.json'))]
 if gate_rows:
  names=('raw_missing','too_close','too_far','support_under5','mixed_depth_edge','geometry_rejected','accepted')
  h+='<details open><summary>Где именно пропадает глубина: разбор исходных фильтров</summary><p>По 12 равномерно выбранных кадрам на маршрут, исходные SP-запросы и карты, без GT и изменения масок. Непересекающиеся причины указаны в порядке первой отказавшей проверки.</p><table><tr><th>Маршрут / запросы</th><th>Нет raw-Z</th><th>Близко</th><th>Далеко</th><th>Мало соседей</th><th>Граница глубин</th><th>Геометрия</th><th>Принято</th></tr>'
  for r in gate_rows:
   h+=f'<tr><td>{r["case"]} / {r["query_points"]}</td>'+''.join(f'<td>{r["counts"][name]}</td>' for name in names)+'</tr>'
  h+='</table><p>«Нет raw-Z» означает отсутствие положительной конечной глубины уже в подготовленной карте. Это не доказывает конкретную физическую причину: дальность, закрытие, текстура и отказ стерео здесь не разделены. «Мало соседей» — менее пяти валидных пикселей в3×3; «граница» — перепад глубины более10% локального минимума. Эти маски воспроизведены и сверены со штатным provider на всех пикселях. Это выборочная диагностика, отдельно от полных счётчиков birth-depth выше.</p></details>'
 coverage=D/'birth-coverage.json'
 if coverage.exists():
  c=json.loads(coverage.read_text());h+='<details><summary>Сколько запросов не получает birth-depth на всём маршруте</summary><table><tr><th>Маршрут</th><th>Кадры</th><th>Валидные запросы SP</th><th>Без birth-depth</th><th>Доля</th></tr>'
  for r in c['rows']:h+=f'<tr><td>{r["case"]}</td><td>{r["frames"]}</td><td>{r["valid_queries"]}</td><td>{r["missing_birth_points"]}</td><td>{100*r["missing_fraction"]:.1f}%</td></tr>'
  h+='</table><p>Полные проходы с исходной native-depth: all, а при отсутствии его birth-лога — point_budget с неизменной birth-выборкой. Учитывается каждый валидный запрос при рождении; один физический объект может встречаться несколько раз. Это статистика входов без GT. Проверка far_init подтверждает неизменное покрытие стереоприорами: новое начальное значение действительно назначено всем отсутствующим глубинам, а не оказалось пустым изменением.</p></details>'
  if c.get('neural_birth_coverage'):
   h+='<p>После слабого заполнения UniDepth доля запросов с назначенным birth-prior: '
   h+='; '.join(f'{r["case"]}/{r["family"]}: {100*r["native_fraction"]:.1f}% → {100*r["completed_fraction"]:.1f}%' for r in c['neural_birth_coverage'])
   h+='. Это покрытие назначенными приорами, а не подтверждённая точность глубины. Рост покрытия сам по себе не гарантирует снижение APE.</p>'
  if c.get('neural_cost'):
   cost=c['neural_cost'];h+=f'<details><summary>Во что обходится нейрозаполнение и где предел ускорения</summary><p>Исходный Terra mono_raw: {cost["calls"]} вызовов заполнения занимают суммарно {cost["completion_total_s"]:.1f} с из {cost["whole_cached_run_s"]:.1f} с ({100*cost["completion_wall_share"]:.1f}%). Медиана вызова с чтением изображения и постобработкой — {1000*cost["completion_p50_s"]:.1f} мс. Разница общего времени с контролем — {cost["observed_wall_difference_s"]:.1f} с; это одна пара без зарегистрированных чужих GPU-процессов.</p><p>Даже идеальное удаление половины этих вызовов даёт только {cost["ideal_half_completion_saving_s"]:.1f} с экономии при неизменной остальной работе. Это расчётный предел, не измеренное ускорение. Пропускать каждый второй кадр вслепую нельзя: фаза источников меняется при заполнении окна, а начальная глубина использует медиану трёх предыдущих кадров. Оптимизация должна сохранить этот контракт либо отдельно измерить последствия его изменения. Все числа относятся к запуску с кешем SP/CT3.</p></details>'
 if premise.exists() and proxy.exists():
  q=json.loads(premise.read_text());p=json.loads(proxy.read_text());t=q['moving_window_totals'];promoted=sum(len(w['accepted']) for w in p['windows']);scored=sum(w['scored_points'] for w in p['windows'])
  h+=f'<details open><summary>Почему late-depth не закрывает большинство пропусков M3ED</summary><p>Проверена сама предпосылка: появится ли глубина позже. В семи выбранных движущихся CT3-окнах из{t["missing"]} исходных точек без birth-depth лишь{t["later_three_span4"]} ({100*t["later_three_span4"]/t["missing"]:.1f}%) имеют хотя бы три последующих native-depth с разносом≥4кадра — ещё до проверок геометрической достоверности.</p><p>Среди{t["GT_valid_missing"]} таких точек с пригодной GT-триангуляцией {t["GT_missing_beyond_configured_range"]} ({100*t["GT_missing_beyond_configured_range"]/t["GT_valid_missing"]:.1f}%) дальше настроенного предела{q["configured_range_max_m"]:.2f}м. Поэтому отсутствие глубины часто связано с дальностью и устройством выборки, а не с временной дыркой карты.</p><p>Дополнительно испытан CPU-прототип: метрическое перемещение оценивается по другим stereo-born точкам и причинным gyro-поворотам, без текущих translation/depth BA. Он подтвердил{promoted} новых глубин; пригодный GT есть лишь у{scored}, остальные относятся к стационарному окну без параллакса. Такого охвата недостаточно для вывода об улучшении одометрии; новая APE здесь не измерялась.</p><p>Нужно отличать дальние bearing-наблюдения от точек, которым скоро станет доступна метрическая глубина. Данные не поддерживают простое ожидание, что большинство пропусков восстановится внутри12-кадрового окна. Это выбранные окна и диагностическая GT+CT3-триангуляция, не полная статистика маршрута и не измеренная LiDAR-глубина. <a href="../depth-research-2h-20261205/promotion-premise.json">Проверка предпосылки</a>, <a href="../depth-research-2h-20261205/promotion-proxy.json">прототип</a>.</p></details>'
  born=q['target_depth_by_birth_status']['birth_valid'];missing=q['target_depth_by_birth_status']['birth_missing']
  h+=f'<p><b>Поздняя глубина также имеет разное качество.</b> В диагностической GT+CT3-выборке медиана абсолютной относительной ошибки позднего stereo-Z — {100*born["median_abs_relative_error"]:.1f}% у точек с валидной birth-depth ({born["observations"]} наблюдений) и {100*missing["median_abs_relative_error"]:.1f}% у точек без неё ({missing["observations"]}). Это согласуется с пользой фильтра drop-missing-birth: исходное наличие глубины отбирает более надёжные точки. Выборочная статистика не даёт причинной оценки вклада каждого фактора BA.</p>'
 h+='<p><b>Следующий исследовательский шаг.</b> Наиболее подтверждённая метрическая опора для M3ED — свежие независимые стереоякоря из первого этапа. Для общей настройки нужно испытать единый причинный критерий их доверия и коррелированных depth-ошибок на всех маршрутах; выбор разных весов по тестовому GT будет переобучением протокола. Оптимизацию частоты UniDepth следует оценивать отдельно, сохраняя наблюдения и правила инициализации. Новые эксперименты за пределами этого этапа здесь не запускаются.</p>'
 h+='<p>Лимит нового этапа: '+html.escape(a['grant']['deadline_UTC'])+'; GPU останавливается за10мин до него. Только существующая GPU, без платных ресурсов. Приватный драйвер восстановлен без изменения системы; own/device память и чужие PIDs логируются. Причинный потоковый выход может отставать от записи; работа в реальном времени не гарантируется. APE выравнивается по всему маршруту только при последующей оценке, без передачи GT методу.</p><p><a href="../depth-research-2h-20261205/analysis.json">Данные нового этапа</a>; сетапы depth2h-* в KG и per-job ClearML. Выводы review:draft.</p></section>'
 return h
