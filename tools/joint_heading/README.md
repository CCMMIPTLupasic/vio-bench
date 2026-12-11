# Joint visual + gyro-heading: CPU reference

## Metric visual + full SO(3) gyro (11.12.2026)

Первый совместный CPU-прототип механизмов MAC-VO/LBDU, **без обученных весов**.
Состояния — общие camera poses, world landmarks и body-frame gyro bias.
Опциональный `metric3d` переносит covariance `[u,v,inverse depth]` в 3D с cross
terms; исходный `pixel_depth` остаётся доступен. Точки без depth сохраняют
pixel factors. Это first-order inverse-depth approximation, не точная модель
распределения depth и не автоматическая калибровка CT3 confidence.

`gyro_factor="so3"` использует все оси, интерполирует bias внутри интервала
и распространяет measurement covariance в right-local rotation tangent.
Bias uncertainty учитывается через общие состояния. Measurement covariance
заморожена при исходном bias/gain; posterior curvature остаётся номинальной.

Одно offline-окно запускается отдельной командой:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tools.joint_heading.metric_replay --input /path/to/packet.npz \
  --config tools/joint_heading/metric-so3.example.json --mode bias \
  --out runs/metric-so3
```

Старый prefix runner `replay` отклоняет SO(3): его scalar heading readiness
не предназначена для новой модели. Новая команда выдаёт offline raw solve,
а не обещание online/full-route VIO. Seed используется только для инициализации.

Bias-модели: `constant`, `random_walk`, `smooth` и `dynamics`.
`smooth` задаёт proper covariance от начального bias, неопределённой начальной
скорости bias, random walk его скорости и исходной bias diffusion.
`dynamics` принимает экспорт локальной модели `db/dt = A b + c`:

| Optional packet field | Shape / meaning |
|---|---|
| `bias_dynamics_A` | `(F-1,3,3)`, derivative Jacobian, 1/s |
| `bias_dynamics_c` | `(F-1,3)`, affine bias rate offset, rad/s² |
| `bias_dynamics_Q` | `(F-1,3,3)`, SPD continuous bias process density |
| `bias_dynamics_available_after_s` | `(F-1,)`, actual prediction availability |
| `gyro_measurement_Q` | `(N_gyro,3,3)`, SPD continuous measurement density |

Dynamics fields нужны вместе; metadata требует `bias_dynamics_scope` =
`conditional_affine_process` и `bias_dynamics_provenance`. Для gyro Q нужны
`gyro_covariance_scope` = `continuous_measurement_noise_density` и provenance.
Total posterior covariance сюда не подходит. Prefix отклоняет недоступные
предсказания. Пока это интерфейс для будущих learned predictions: author networks
не загружались, полный LBDU использует также акселерометр, которого в packet нет.

Результаты и отрицательные абляции:
[metric-gyro-fusion](../../docs/research/2026-12-11-metric-gyro-fusion-results.md).
Смена поверхности остаётся вне этого эксперимента.

## Совместная модель скрытого heading (10.12.2026)

`angular_joint.py` отдельно проверяет шум обоих угловых сигналов: скрытые
heading, gyro bias, общий visual drift и постоянный angular gain. Это
диагностическая модель записанных потоков; она не заменяет raw BA ниже.
Поддерживаются отдельные режимы шума heading и increments, Student-t и
совместная маргинальная Gauss–Newton covariance. Robust covariance использует
замороженные IRLS веса; её калибровка не предполагается.

Исследование и сопоставление со статьями:
[angular-fusion-literature](../../docs/research/2026-12-10-angular-fusion-literature.md).
Воспроизводимый CPU Monte Carlo без датасетов и inference:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tools.joint_heading.night_study --out runs/angular-night \
  --seeds 500 --samples 480 --max-seconds 21600
```

500 seeds × 6 сценариев × 7 моделей. `progress.json` содержит PID и счётчик,
`trials/` — результаты включая отказы, `summary.json` и `RESULTS.md` — сводки,
`complete.json` — завершение/лимит. Лимит проверяется между ограниченными
trials и может быть превышен на длительность одного trial. Повтор той же команды
продолжает незавершённые jobs, проверяя source hashes и весь протокол.
Synthetic quality берётся из генератора шума, это не CT3 confidence.

Общий bias и visual drift по двум сигналам могут быть неоднозначны. Небольшой
residual и численная сходимость сами по себе не доказывают правильную калибровку.

Экспериментальный решатель по сырым пиксельным, depth- и gyro-факторам.
Общие переменные: позы камеры, 3D-точки, медленно меняющийся bias гироскопа;
в `bias_gain` дополнительно постоянная ошибка масштаба угловой скорости.
Акселерометра здесь нет. Это ограниченный по размеру CPU-прототип для проверки
модели, а не замена нативного LEAP BA и не подтверждение улучшения APE.

## Быстрый запуск без GPU и датасетов

Из корня репозитория, Python 3.9+ с NumPy/SciPy:

```bash
python3 -m venv .venv-joint
.venv-joint/bin/python -m pip install -r tools/joint_heading/requirements-cpu.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
.venv-joint/bin/python -m tools.joint_heading.demo --out runs/joint-demo/input.npz
.venv-joint/bin/python -m tools.joint_heading.replay \
  --input runs/joint-demo/input.npz \
  --config tools/joint_heading/reference.example.json \
  --mode bias_gain --out runs/joint-demo/bias-gain
```

Демо — идеализированная синтетика с точными визуальными начальными позами,
известным внесённым bias и gain. Это проверка исполнения и протокола, не качества
на реальных данных. Повторный запуск требует нового имени выхода.
Все четыре режима одной командой:
`VIO_JOINT_PYTHON=.venv-joint/bin/python bash tools/joint_heading/run_demo.sh runs/new-demo`.

На одном пакете сравниваем четыре режима с одинаковым конфигом:

| `--mode` | Факторы / параметры |
|---|---|
| `visual` | Пиксели + доступная глубина |
| `fixed` | Те же факторы + gyro, bias и gain фиксированы из конфига |
| `bias` | Совместная оптимизация bias с random walk |
| `bias_gain` | Bias + постоянный gyro gain; нужен разнообразный поворот |

Первоначально выход визуальный. Начало движения определяется по визуальному
смещению/повороту относительно первой позы; gyro калибруется параллельно.
Через `warmup_s` после обнаруженного движения совместный результат разрешается,
если решатель сошёлся, не достиг границ и проходят проверки неопределённости и
информативности. Иначе выход остаётся визуальным с причиной в диагностике.
Каждый префикс решается заново из исходных priors; предыдущий posterior повторно
как независимое измерение не используется. Это дороже fixed-lag реализации.

`traj_tum.txt` содержит только успешно оценённые контрольные моменты, без
интерполяции пропусков. `diagnostics.jsonl` сохраняет этап, bias/gain, дисперсии,
условный вес gyro и причины пропусков; `summary.json` — сводку;
`receipt.json` — хеши входа, конфига и кода. Выбор точки тела/камеры задаётся
`--output-frame camera|body`. По умолчанию камера.

## Реальные данные: экспорт из сохранённого SP+CT3

Нужны qualified runtime с `rgbd_inputs.py`, зарегистрированная глубина ASL,
`capture/traj_tum.txt`, `capture/track_cache` и `capture/query_points`, IMU CSV
и sidecar с `T_imu_cam` (camera → IMU/body). Инференс при экспорте не запускается.

```bash
python -m tools.joint_heading.export_native \
  --runtime-source /path/to/qualified/runtime \
  --asl /path/to/registered-depth-ASL --capture /path/to/capture \
  --imu-config /path/to/imu.json --imu-csv /path/to/imu.csv \
  --imu-timestamp-unit ns --trajectory-frame camera \
  --up-world 0 0 1 --max-frames 96 --out runs/my-prefix.npz
python -m tools.joint_heading.replay \
  --input runs/my-prefix.npz --config /path/to/dataset-profile.json \
  --mode bias --out runs/my-prefix-bias
```

**В примере `up_world=[0,0,1]`, frame и noise — только шаблон.** Укажите единичный
up именно в мировой системе seed-траектории, фактическую camera/body-конвенцию,
знак clock offset и собственные шумы. Экспортёр не выравнивает native world по
гравитации автоматически. CSV — числовые колонки timestamp,gx,gy,gz (рад/с),
без заголовка; дополнительные колонки игнорируются. Часы камеры и gyro должны
совпадать после `imu_time_offset_s`, который **прибавляется к IMU timestamp**.

Выбирается первый непрерывный участок seed-поз с точным соответствием ASL
timestamp, без интерполяции и без выбора по GT. Точки сохраняют source ID;
отсутствие глубины в кадре рождения не удаляет трек. Нет source внутри выбранного
участка — точка не перепривязывается к новому source. Target доступен только к
концу окна предсказания CT3. Пропущенный raw confidence вызывает ошибку;
`--allow-nominal-confidence` и `confidence_mode="nominal"` явно разрешают
номинальную ковариацию вместо отсутствующего score. Видимость не заменяет score.

Нужно оставить **больше 7 секунд после обнаружения движения внутри exported
seed span**. 96 кадров при 30 Hz этого не дают. Для первого опыта используйте
проверенное прореживание capture, ограниченный длинный префикс, либо отдельно
зафиксированный короткий warmup как абляцию. Предел 256 кадров — защита этого
плотного covariance-reference, не алгоритмическое требование VIO.

Для старого формата сохранённых CPU-окон M3ED:

```bash
python -m tools.joint_heading.convert_saved \
  --root /path/to/vio-bias-hypotheses-20261209/inputs --window 201 \
  --up-world 0 -1 0 --allow-nominal-confidence \
  --out runs/m3ed-201.npz --config-out runs/m3ed-201.json
```

Здесь up указан в gauge первой камеры и тоже требует проверки. Старые окна
не содержат raw confidence; target-наблюдения допускаются только в конце всего
сохранённого окна. Короткое окно не проверяет семисекундную инициализацию.

## Политика весов и границы модели

Все поля конфига: [config.py](config.py). В `reference.example.json` находятся
**исследовательские значения, не откалиброванные параметры датасета**.
`max_nfev` ограничивает внешние итерации; `linear_tolerance` и
`linear_max_iterations` — точность и бюджет внутренних LSMR-решений. Слишком
неточные линейные шаги могут исчерпать внешний бюджет даже на хорошем окне.

* Pixel covariance: `C = C_nominal / confidence**confidence_power`.
  Если `pixel_covariance` уже предоставлена, она используется как окончательная
  covariance без повторного масштабирования. Depth precision дополнительно
  умножается на `confidence**depth_confidence_power`.
  Порог `confidence_min` настраивается; 0.9 не зашит. Нулевой score удаляет target.
* Bias: `b[k+1]-b[k] ~ N(0, bias_walk² * dt)`; correction gyro:
  `(omega-b)/(1+gain)`. Bias имеет рад/с, density — рад/с/√Hz,
  `bias_walk` — (рад/с)/√с; gain безразмерный.
  `bias_bound_rad_s` ограничивает абсолютный bias по каждой оси, не поправку к prior.
* Latent bias/gain оптимизируются совместно. Их covariance не добавляется
  второй раз в шум того же gyro-фактора.
* Сумма относительных весов 1 относится к диагностике **одного heading**.
  `reported_gyro_weight = S_visual/(S_visual+S_gyro)` — независимая локальная
  аппроксимация. Коррелированные joint-позы не смешиваются повторно этим весом.
  Абсолютные дисперсии сохраняются; этот вес сам по себе не доказывает надёжность.
* Наблюдаемость: data-only tangent одного общего bias (и gain), после исключения
  поз/точек, без prior-информации. Это диагностический gate, не доказательство
  наблюдаемости каждого random-walk узла. Covariance локальная, после robust
  weighting; это не эмпирически откалиброванная вероятность ошибки.
* Полный SO(3) gyro поворачивает body forward; heading проецируется на плоскость
  с заданным up. Наклон учитывается; вертикальный forward вырожден.
* Опциональные `depth_gradient` и `depth_ambiguous` позволяют связать пиксельную
  ошибку с глубиной и убрать только depth на неоднозначной поверхности. Native
  экспорт пока их **не оценивает**: без них используется условно независимая
  depth-модель. Полная смесь соседних поверхностей и коррекция трека не реализованы.
* Без глубины точка остаётся bearing-наблюдением; метрический scale без достаточных
  depth-опор не объявляется наблюдаемым. GT-файлы не допускаются в optimizer packet.

Пакет — строгая NPZ-схема `vio-bench.joint-heading.v1` из [packet.py](packet.py):
camera→world `seed_Twc`, исходные uv/IDs, inverse optical-Z и precision,
source/query flags, confidence, availability, timestamps, gyro, K и extrinsics.
Нет гарантии online-causality: CT3-кэш и финальные seed-позы могут использовать
будущий контекст. Соблюдение availability внутри replay не устраняет это.

Отбор ограниченного числа точек сначала покрывает соседние пары кадров разными
поколениями треков. Если `max_points` не хватает для `min_points` общих опор на
каждой паре, префикс явно отклоняется. Это консервативная проверка связности;
последующая проверка ранга всё равно нужна. Полностью пустые начальные/конечные
кадры native seed отрезаются при экспорте без изменения source ID и привязок.

## Передача оператору

[joint-heading.example.json](../gpu_handoff/joint-heading.example.json) добавляет
один native capture → CPU export → четыре CPU reference-режима. Пустой
`native_confidence_variants` отключает прежние шесть cached GPU-прогонов.
Сначала скопируйте успешные baseline args и dataset-specific profile, заполните
пути/frame/up/units, затем `run_matrix.py --manifest ... --check-inputs`.
Планирование не импортирует torch/CUDA/ClearML. В этой работе CUDA не запускалась.
Общий APE можно включить полем `gt` native trial: нужна достаточная общая поддержка,
правильный frame и одинаковые timestamp; один emitted pose для APE недостаточен.

CPU-проверки:

```bash
python -m pytest -q tools/joint_heading tools/gpu_handoff
```


## Проверка локальной APE, 10.12.2026

Восемь коротких M3ED окон проверены на CPU. На общей квалифицированной поддержке
четырёх окон новый visual BA даёт 0,61501 м, fixed gyro 0,60987 м, bias 0,60996 м,
bias/gain 0,60998 м. Сохранённый native visual на тех же позах — 0,26205 м.
Это не подтверждает улучшение: CPU visual пока не воспроизводит native качество.
На всех шести парно сошедшихся окнах fixed gyro ухудшает APE на 21,26%; bias/gain
квалифицируются лишь на 4/8 окон. Отдельный SE(3) на окне, scale 1; не full-route.
Полные строки, сбои и ограничения — в [результатах](../../docs/research/RESULTS.md).

## Уменьшенная калибровка и временная информация

Опциональное поле `bias_model`: `random_walk` сохраняет прежний bias в каждом
кадре; `constant` задаёт один общий 3D bias на весь решаемый префикс;
`heading` — одну общую поправку вдоль начальной body-up оси. Остальные компоненты
в последнем варианте фиксируются на `bias_prior_mean`. Гироскоп интегрируется
полностью в SO(3). Поля `bias_parameter_basis` и `calibration_common_basis` в
результате решателя явно задают перенос ковариаций и Fisher-диагностики.

Пример: [reduced-heading.example.json](reduced-heading.example.json). Это такой же
неоткалиброванный шаблон, как основной example; используйте свои noise/up/frame.
`--mode bias_gain` добавляет общий gain; `gain_conditional_data_information`
измеряет data-only информацию gain после исключения поз, точек и bias,
нормированную на его prior. Условный fixed-gain результат не маргинализирует
неопределённость gain. Выбор такого результата в исследовательском отчёте
не подключён к автоматическому включению gyro в replay.

`temporal_calibration.calibrate` — отдельная **скалярная диагностическая** модель:
разница интегрированного gyro и visual поворота оценивает bias/gain по истории.
Каждый вызов использует исходный prior, а не переиспользованный posterior.
Информационный порог оставляет prior-неопределённость в слабых направлениях.
`visual_drift_sigma` добавляет общую неопределённость визуального углового дрейфа:
она не усредняется как независимый шум отдельных кадров.

Эта функция условна на visual-регрессоре и заданных дисперсиях приращений;
она не решает полную errors-in-variables задачу, не даёт совместную covariance
поз/точек, не является сертифицированной сенсорной калибровкой. Gaussian point
estimate не ограничивается физическими границами, но выход за них запрещает
допуск параметров. Синтетический quality не называется CT3 confidence.

Повторная CPU-проверка M3ED: общий bias улучшил квалифицированное покрытие
с 4/8 до 6/8 окон; на одинаковых шести окнах общий 3D bias даёт 0,66311 м,
heading bias + gain — 0,66301 м против 0,61532 м у visual. Улучшение сходимости
не стало улучшением APE. Подробности — в исследовательских результатах.
