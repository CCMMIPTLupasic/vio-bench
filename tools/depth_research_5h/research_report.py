"""One evolving report section for the user's bounded depth/scale research."""
import html,json,re
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
def data():return json.loads((D/'analysis.json').read_text()) if (D/'analysis.json').exists() else None
def summary():
 a=data()
 if not a:return None
 checked=a['live_validation'];text=[]
 for r in checked:
  raw=a['paired']['m3ed']['APE_SE3_m'][r['variant']]
  corrected=a['paired']['m3ed']['APE_SE3_m'][r['variant']+'/scaled']
  text.append(f'{r["variant"]}: {raw:.3f}→{corrected:.3f}м')
 gt=a['paired']['m3ed']['GT']
 return '05.12: свежие стереоякоря внутри потокового M3ED, '+', '.join(text)+f'. На тех же{gt}GT, SE(3), масштаб1; прошлые позы неизменны. Новая серия: {a["current_full"]} полных проходов, {len(a["learned"])} модельных probes; n1. SP/CT3-инференс исключён из времени cached-прогонов.'
def section():
 a=data()
 if not a:return ''
 esc=html.escape;n=lambda x:'—' if x is None else f'{x:.3f}'
 h='<section id="depth-research-5h-20261204"><h2>Пять часов исследования: глубина и масштаб</h2><p><b>'+esc(summary())+'</b></p>'
 t=a['paired']['terrasentia']['APE_SE3_m']
 if 'mono_raw' in t:h+=f'<p><b>Terrasentia: слабое заполнение birth-depth через UniDepth — {t["all"]:.3f}→{t["mono_raw"]:.3f}м ({100*(1-t["mono_raw"]/t["all"]):.1f}% ниже), те же1773GPS.</b> n1, воспроизводимость по повторным запускам ещё не измерена. На M3ED эта же идея не дала заметного выигрыша.</p>'
 h+='<p><b>Первый этап остановился по пятичасовому лимиту.</b> Тогда завершились новые варианты M3ED, Terrasentia и Rosario; Park/Garden были не закончены. Таблица ниже также получает завершённые результаты дополнительного двухчасового этапа. Старые all/drop/late сохранены отдельно. Прерванные из-за ожидания пустой GPU задания повторены в каталогах *_shared.</p>'
 h+='<p>Главный проверенный результат — независимая метрическая оценка перемещения по стереобазе исправляет большую часть ошибки M3ED. Это уже совместный проход с новыми стереоизмерениями, а не переигрывание старых якорей. Общая настройка: SuperPoint/CoTracker3 из неизменного кеша, визуальный BA + причинный gyro-heading, акселерометр выключен. Для M3ED сохранена ранее подобранная поправка +1,5 px; один маршрут не доказывает переносимость этой калибровки.</p>'
 svg=D/'m3ed-approaches.svg'
 if svg.exists():
  drawing=svg.read_text();drawing=drawing[drawing.index('<svg'):];drawing=drawing.replace('<svg ','<svg data-preview-keep="true" ',1)
  h+=drawing
 h+='<details open><summary>APE по каждому датасету: единая временная поддержка</summary><p>Все значения вычислены заново на пересечении одинаковых GT timestamps и позиций. Для каждого выхода — одно выравнивание SE(3) на весь маршрут, масштаб фиксирован. «Арх.» — прежний завершённый контроль на тех же входах; новые all/drop/late M3ED воспроизвели его численно. Terra — GPS-позиции с принятой нулевой высотой.</p><table><tr><th>Вариант</th>'
 for c in ('m3ed','terrasentia','rosario','park','garden'):h+='<th>'+c+'</th>'
 h+='</tr>'
 order=('all','drop','late','no_residual','no_source','no_self','metric_consensus','point_budget','birth_only','far_init','live_all/scaled','live_late/scaled','mono_raw','mono_stereo')
 for policy in order:
  h+='<tr><th>'+esc(policy)+'</th>'
  for case in ('m3ed','terrasentia','rosario','park','garden'):
   rows=[r for r in a['runs'] if r['case']==case and r['label']==policy]
   h+='<td>'+((n(rows[0]['APE_paired_m'])+(' <small>арх.</small>' if rows[0]['archived'] else '')) if rows else 'ещё нет')+'</td>'
  h+='</tr>'
 h+='<tr><th>Общие GT</th>'+''.join('<td>'+str(a['paired'].get(c,{}).get('GT','—'))+'</td>' for c in ('m3ed','terrasentia','rosario','park','garden'))+'</tr></table><p>n=1. Небольшие различия не считаются устойчивым выигрышем. Отсутствующая строка — не нулевая ошибка и не доказательство неработоспособности метода.</p></details>'
 m=a['paired']['m3ed']['APE_SE3_m']
 h+=f'<p><b>Вывод по вмешательствам:</b> на Terra удаление обоих self-gates снижает late-depth{t["late"]:.3f}→{t["no_self"]:.3f}м; одной residual-проверки — до{t["no_residual"]:.3f}м; source-проверки отдельно почти ничего не меняет. Это поддерживает гипотезу самоблокировки для данного режима. На M3ED снятие этих проверок почти не помогает. Ограничение повторных весов ухудшило M3ED до{m["point_budget"]:.3f}м, birth-only — до{m["birth_only"]:.3f}м. Старый raw birth-only относится к другому геометрическому режиму и не заменяет этот контроль.</p>'

 h+='<details><summary>Какие гипотезы разделяем</summary><table><tr><th>Подход</th><th>Источник метров и механизм</th><th>Ограничение</th></tr>'
 for title,mechanism,limit in [
 ('no_residual / no_source / no_self','Убираем отдельно проверки согласия нового stereo-depth с текущим BA. Остальные условия late-depth сохранены.','Проверяют возможность самоблокировки; согласие с текущей картой не доказывает правильный масштаб.'),
 ('metric_consensus','Стерео3D-точки разных кадров должны давать согласованное общее перемещение. Для проверки не используем BA translation.','Вращения и исходная projectability всё ещё зависят от визуального графа; пороги эвристические.'),
 ('point_budget / birth_only','Ограничиваем суммарный вес повторной глубины одной точки либо оставляем только глубину рождения.','Новая метрическая информация не появляется; проверяется переучёт коррелированных наблюдений.'),
 ('Sparse stereo scale','Свежие 240 LK-точек, сопоставление стерео, gyro-вращения и four-view refine: окно1,8с каждые9с. Готовая хорда корректирует лишь будущие шаги.','Есть ограничения min1м и gain0,8–1,25; поправка M3EDунаследована. Отсчёт окон начинается с визуальной инициализации (~0,84с).'),
 ('mono_raw','UniDepthV2 даёт слабый метрический prior только точкам без birth-depth; исходные стереоприоры и target-depth остаются прежними.','Масштаб нейросети — обученный prior, возможна доменная ошибка. Шум25% — проверяемая эвристика.'),
 ('mono_stereo','Структура глубины UniDepth, масштаб из надёжных stereo-пикселей того же кадра; текущий BA в оценке масштаба не участвует.','Нужно ≥30 опорных пикселей, logMAD<0,25; ошибка confidence — только относительный ранг внутри изображения.')]:h+='<tr><td>'+esc(title)+'</td><td>'+esc(mechanism)+'</td><td>'+esc(limit)+'</td></tr>'
 h+='</table></details>'
 h+='<details><summary>Время и память новых полных проходов</summary><p>Измерен сам проход процесса до его завершения; выгрузка ClearML и оценка по GT во время обработки не входят. Для live_* включены новые стереоизмерения, для mono_* — новый UniDepth-инференс. Ни одна строка cached-серии не включает SP/CT3-инференс или подготовку исходных depth-карт.</p><table><tr><th>Датасет / вариант</th><th>Обработка / запись,с</th><th>Доля</th><th>Кадр p50/p95,мс</th><th>GPU alloc/reserved,MiB</th><th>GPU own/device,MiB</th><th>RAM,MiB</th></tr>'
 for r in a['runs']:
  if r['archived'] or r['method']!='heading':continue
  h+='<tr><td>'+esc(r['case']+'/'+r['policy'])+'</td><td>'+f'{r["wall_s"]:.1f} / {r["recording_s"]:.1f}'+'</td><td>'+f'{r["ratio"]:.2f}×'+'</td><td>'+f'{r["p50_s"]*1000:.1f} / {r["p95_s"]*1000:.1f}'+'</td><td>'+f'{r["allocated_MiB"]:.0f} / {r["reserved_MiB"]:.0f}'+'</td><td>'+f'{r["own_GPU_MiB"] or 0:.0f} / {r["device_MiB"] or 0:.0f}'+'</td><td>'+f'{r["RAM_MiB"]:.0f}'+(' ⚠ чужой GPU-процесс' if r['contention'] else '')+'</td></tr>'
 h+='</table><p>Allocated — максимальная живая память тензоров PyTorch. Reserved — пул CUDA allocator, включая свободные блоки. Own — память процесса по NVML, включая CUDA context и библиотеки; device — занятая память всей видеокарты, включая рабочий стол и чужие процессы. Сэмплируемые пики могут пропустить короткий всплеск. p50/p95 кадра — в основном после прогрева; число wall/record включает запуск и инициализацию. Результат одного запуска не доказывает ускорение.</p></details>'
 h+='<details><summary>Новые модели глубины: измерена осуществимость, ещё не APE</summary><p>12 кадров, распределённых по каждому маршруту, три инференса каждого; warm-статистика по двум последним. Измерение включает перенос входов/выходов и синхронизацию CUDA. UniDepth-small получает известный K. FFS: официальный23-36-37,8итераций,maxdisp192,AMP; для Rosario выполнена дополнительная ректификация по явным R,t. Нейросетевому stereo M3ED эмпирические +1,5px не прибавлялись.</p><table><tr><th>Датасет / модель</th><th>Warm p50/p95,мс</th><th>GPU alloc / own,MiB</th><th>Медиана depth / sparse-depth</th><th>Разброс медиан по кадрам</th></tr>'
 for r in a['learned']:
  h+='<tr><td>'+esc(r['case']+'/'+r['model'])+'</td><td>'+f'{r["warm_p50_s"]*1000:.1f}/{r["warm_p95_s"]*1000:.1f}'+'</td><td>'+f'{r["peak_allocated_MiB"]:.0f}/{r["own_process_GPU_peak_MiB"] or 0:.0f}'+'</td><td>'+n(r['depth_ratio_to_sparse_raw_median'])+'</td><td>'+n(r['depth_ratio_to_sparse_raw_min'])+'…'+n(r['depth_ratio_to_sparse_raw_max'])+'</td></tr>'
 h+='</table><p>Sparse-depth — независимые по отношению к нейросети ZNCC-сопоставления изображений с uniqueness-gate, <b>не ground truth</b>. Это проверка согласованности и масштаба, а не доказанная точность глубины. Полное заполнение нейросетью не доказывает, что исчезли ошибочные точки. FFS потребовал imageio и исправление устаревшего import FeatureAtt; UniDepth — только отложенный импорт training logger. Первая неудачная попытка и последующие исправленные результаты сохранены отдельно.</p></details>'
 h+='<details><summary>Проверки, ограничения и воспроизведение</summary><p>Для actual live-scale независимый скрипт повторно вычисляет SE(3) RMSE, восстанавливает каждый приращённый шаг по журналу gain, проверяет два префикса, неизменность quaternion и точное совпадение исходного heading с контролем. Старые позы не переписываются. GT читается только после завершения прохода.</p><p>Среда: существующая RTX5060Ti16GB, torch2.8/cu128. Системный NVIDIA userspace не совпадает с загруженным kernel-драйвером; использована только приватная ELF64 библиотека совпадающей версии580.178.04. Общие драйверы и данные не изменялись. Системный диск переполнен: активные файлы в tmpfs, каждый завершённый job сохраняется в ClearML и собирается на Mac. ClearML отклоняет scalar events из-за квоты, но принимает JSON-метрики и прочие артефакты. На Paperclip время не тратится по прямому указанию пользователя.</p><p>Источник чисел: <a href="../depth-research-5h-20261204/analysis.json">analysis.json</a>; проверка: <a href="../depth-research-5h-20261204/live-independent-check.json">live-independent-check.json</a>. Точные команды, sourceSHA, ClearMLtaskid, coverage и логи — в results/depth-research-5h-20261204/gpu/. Сетап каждого варианта зарегистрирован в kg до запуска, выводы review:draft. Новые GPU-задания прекращаются за15мин до абсолютного лимита; незавершённое обозначается отдельно, не выдаётся за результат.</p></details></section>'
 h+=final_sections(a)
 return h

def final_sections(a):
 h='<details open><summary>Фактическое покрытие и незавершённое</summary><table><tr><th>Маршрут</th><th>Обработано входов</th><th>Выдано поз</th><th>Позы / входы</th><th>GT использовано / всего</th></tr>'
 for case in ('m3ed','terrasentia','rosario','park','garden'):
  rows=[r for r in a['runs'] if r['case']==case and r['method']=='heading']
  r=next((x for x in rows if x['label']=='all'),rows[0]);frames=r['input_frames'];emitted=r['emitted_frames']
  h+=f'<tr><td>{case}{" (архив)" if r["archived"] else ""}</td><td>{frames}</td><td>{emitted}</td><td>{100*emitted/frames:.2f}%</td><td>{r["GT_native"]}/{r["GT_total"]}</td></tr>'
 h+='</table><p>Интервал инициализации не выдаёт окончательных поз. Полное число входов не означает100% покрытия выходом. Новые Park/Garden-кандидаты не включены в полные APE.</p>'
 partial=D/'gpu/jobs/park/metric_consensus/full/online/events.jsonl'
 if partial.exists():
  rows=[json.loads(s) for s in partial.read_text().splitlines() if s.strip()]
  h+=f'<p>Исторический частичный Park/metric_consensus первого этапа: {len(rows)} из4380 входов ({100*len(rows)/4380:.1f}%). Он остановлен первым дедлайном. Повторы и остальные недостающие варианты относятся к новому двухчасовому этапу выше; частичная APE не подменяет полный результат.</p>'
 h+='</details>'
 reference=D/'reference-comparison.json'
 if reference.exists():
  q=json.loads(reference.read_text())
  h+=f'<details open><summary>M3ED: нейросетевая глубина проверена по независимому диагностическому референсу</summary><p>{q["frames"]} кадров из фиксированных движущихся окон. GT-позы и сохранённые CT3-треки дают multiview-триангуляцию; это <b>не измеренная LiDAR-глубина</b>. Старые числа опорной проверки и SHA кешей воспроизведены. Сравнение ниже строго на {q["paired_valid_observations"]} одинаковых наблюдениях ({q["paired_valid_points"]} точка); нефизические предсказания исключены одинаковой маской для всех методов.</p><table><tr><th>Глубина</th><th>Медиана Z / Zref</th><th>Медиана относительной ошибки</th><th>Ошибка при равном весе точек</th></tr>'
  for name,row in q['methods'].items():
   s=row['common_stereo'];h+=f'<tr><td>{name}</td><td>{s["observation_median_ratio"]:.3f}</td><td>{100*s["observation_median_abs_rel"]:.1f}%</td><td>{100*s["point_median_abs_rel"]:.1f}%</td></tr>'
  h+='</table><p>Относительная ошибка здесь |Z/Zref−1|, показана её медиана; это не APE и не стандартное среднее AbsRel. Референс выбранных треков может содержать ошибки соответствий, GT и калибровки. Глубина новых моделей не подгонялась под этот референс.</p>'
  for name in ('ffs','unidepth'):
   s=q['methods'][name]['missing_stereo'];h+=f'<p>{name}, там где SGBM не дала глубину: медиана Z/Zref={s["observation_median_ratio"]:.3f}, медиана относительной ошибки={100*s["observation_median_abs_rel"]:.1f}%, физически допустимы {s["observations"]}/{s["eligible_observations"]} предсказаний.</p>'
  h+='<p><b>Вывод:</b> плотность предсказания не равна достоверности. Этот checkpoint/режим FFS не подтвердил преимущество над исправленной SGBM на выборке M3ED. UniDepth заметно смещён по глубине и не годится как сильный метрический фактор без проверки. Его полезность для слабого birth-prior на Terra — отдельный результат, не доказательство точной глубины везде.</p><p><a href="../depth-research-5h-20261204/reference-comparison.json">Полные метрики и per-window сравнение</a>.</p></details>'
 h+='<p><b>Практический выбор после этапа:</b> для M3ED — сохранять независимый стереомасштаб и исследовать его перенос; для Terra — перепроверить слабое нейрозаполнение birth-depth. Универсальный depth-фильтр не найден. Результаты не оправдывают повсеместную замену глубины или отключение target-depth. Полные данные и исходники сохранены; для завершения Park/Garden нужен отдельный следующий вычислительный этап.</p>'
 return h
