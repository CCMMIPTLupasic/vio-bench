# SP + CT3: режим RGB-D

`leap_stereo.py --mode rgbd` использует одну последовательность изображений cam0
и **измеренную optical Z в метрах, уже зарегистрированную в пиксели cam0**.
Правая камера, `baseline_m`, SGBM и IMU в этом режиме не требуются.
SP выбирает точки, CT3 отслеживает их; глубина и её веса поступают только в
инициализацию патчей и bundle adjustment. GPU-инференс полного метода требует
отдельного разрешения пользователя. Подготовка и `--preflight-only` работают на CPU.

## Подготовка имеющихся изображений и depth

В исходном ASL должны быть:

```text
intrinsics.yaml
mav0/cam0/data.csv              # timestamp_ns,filename
mav0/cam0/data/<filename>       # uint8 PNG/JPEG, grayscale или BGR на диске
```

`intrinsics.yaml` содержит `fx, fy, cx, cy, width, height`; камера — pinhole.
Изображения должны быть уже подготовлены с этой калибровкой. Если менялись
размер, crop или undistort, глубину нужно зарегистрировать **после** этих
преобразований. Программа не делает resize, достраивание depth или автокалибровку.

Отдельный CSV глубины: `timestamp_ns,relative_filename`, отсортированный по
возрастающим **исходным** timestamps, без повторов. Поддерживаются uint16 PNG,
NPY и NPZ с ключом `depth_m`. Для NPZ `depth_m` масштаб всегда 1. Для PNG/NPY
масштаб в метры задаётся явно: его нельзя выбирать по внешнему виду картинки.
Depth — осевая Z камеры cam0, не дальность вдоль луча и не 8-битная визуализация.

```bash
pixi run python tools/prepare_rgbd.py \
  --asl /path/to/prepared-asl \
  --depth-index /path/to/aligned-depth/data.csv \
  --depth-root /path/to/aligned-depth \
  --depth-unit-scale 0.001 --registered-to cam0 --max-dt-ms 20 \
  --camera-model 'Intel RealSense D435i RGB' \
  --depth-model 'Intel RealSense D435i aligned depth' \
  --imu-model 'Bosch BMI055; в rgbd не используется'
```

Названия в примере относятся к соответствующей D435i, а не к Scout: точная
модель камер/IMU трёх общих Scout-сессий не установлена. Подставлять нужно
проверенные названия своих сенсоров; неизвестное разрешено явно оставить
«не установлено». В проверенных Scout ZIP depth не записана.

Конвертер добавляет `mav0/depth0/data/*.npz` и `depth-manifest.json` в выбранный
ASL, не переписывая изображения и калибровку. Уже существующий depth0/manifest
он не заменяет: для нового варианта нужен отдельный подготовленный ASL.
Общие исходные датасеты на GPU-сервере не являются рабочей папкой конвертера;
производную подготовку хранить отдельно в `/srv/mlteam/workspace/datasets/`.

Сопоставление — ближайший timestamp в допуске; при равенстве выбирается более
ранний. Допускается повторное использование одного измерения глубины для
нескольких изображений; исходные timestamps сохраняются. Это подготовка
offline-данных: ближайший depth может оказаться немного позже изображения.
Известный сдвиг часов можно задать `--depth-time-offset-ns`: corrected depth time
= source time + offset. Автоматического поиска сдвига по GT нет.

Manifest `vio-bench.rgbd.v1` хранит:

- `quantity: optical_z`, `units: m`, `registered_to: cam0`;
- модели камеры, depth-сенсора и IMU; declaration регистрации, исходный CSV,
  масштаб единиц, сдвиг часов;
- SHA256 intrinsics, RGB-индекса, каждого изображения и каждого depth NPZ;
- строку для каждого изображения: исходный и исправленный depth timestamp,
  путь и SHA256 или `path: null`, если синхронной глубины нет.

Совпадение размеров и объявление регистрации не доказывают точность экстринсик.
Исходный RGB-D сенсор/экспортёр должен обеспечить правильную регистрацию.
Проекция из другого сенсора требует K, T, обработки закрытий и осевой Z после
преобразования. Самодельный старый manifest с `schema: 1` без исходных timestamps
и хешей калибровки не принимается; экспортёр должен сохранить полный контракт.

## Проверка входов без GPU и без torch

```bash
pixi run python methods/leapvo/leap_stereo.py \
  --mode rgbd --asl /path/to/prepared-asl --stride 1 \
  --z-max 20 --depth-max-dt-ms 20 --preflight-only \
  --out /path/to/preflight-receipt
```

Эта команда не требует чекпойнтов, LEAP checkout или torch. Проверяет все
выбранные RGB/depth файлы, временную привязку, метры, форму, калибровку и SHA256;
сохраняет `rgbd_preflight.json`. `--stride`, `--t-max` и `--max-frames`
ограничивают проверку теми же кадрами, которые будут поданы методу.

По умолчанию отсутствующая depth оставляет кадр визуальным. Флаг
`--depth-missing-policy error` делает пропуск ошибкой. Неверный хеш/размер,
превышение Δt или отсутствие **всех** валидных метрических опор — ошибка всегда.
Нули, NaN, Inf, отрицательные значения, depth вне диапазона и соседство
near/far границ не заполняются и не получают prior. Их визуальные треки
не отбрасываются из-за отсутствия depth.

## Инференс: подготовленная команда, не разрешение запуска

После отдельного разрешения на GPU применяется существующая среда LEAP/CT3:

```bash
python methods/leapvo/leap_stereo.py \
  --mode rgbd --asl /path/to/prepared-asl --out /path/to/run \
  --leap /path/to/LEAP-VO --weights /path/to/leap_kernel.pth \
  --tracker cotracker3 --cotracker /path/to/co-tracker \
  --cotracker-weights /path/to/scaled_offline.pth \
  --select superpoint --superpoint /path/to/SuperPointPretrainedNetwork \
  --superpoint-weights /path/to/superpoint_v1.pth --track-filter common \
  --stride 1 --z-max 20 --image-channels rgb --fp16
```

`--image-channels gray` — прежнее поведение: grayscale повторяется трижды для
трекера. `rgb` сохраняет цвет для CT3; SP получает RGB→grayscale, не один красный
канал. Default остаётся `gray`; качество RGB против gray здесь не сравнивалось.
Для full pipeline всё ещё передаётся унаследованный аргумент `--weights`;
CT3 загружает свой checkpoint через `--cotracker-weights`.

`--mode stereo --depth-source registered` поддерживается как ранний вариант
написания и нормализуется в `rgbd`. Явный `rgbd` предпочтительнее в отчётах.

## Веса, IMU и системы координат

У каждого валидного пикселя `rho = 1/Z`. Явная **предполагаемая**, не заводская
калибровка шума: `sigma_Z = sigma_abs_m + sigma_rel * Z`,
`sigma_rho ≈ sigma_Z / Z²`, `weight = 1/sigma_rho²`, с ограничением сверху.
Флаги и defaults:

```text
--depth-sigma-abs-m 0.03
--depth-sigma-rel 0.02
--depth-edge-relative 0.1
--depth-max-precision 1000000
```

Масштаб приходит от измеренной метрической глубины. Стереоспецифические LR/robust1
гейты, stereo-depth-scale, stereo-ray correction и adaptive stereo scale с RGB-D
не смешиваются. Совместный accelerometer/gyro RGB-D backend пока не добавлен.

По умолчанию RGB-D выдаёт `T_wc`, позу **камеры**: это явно отражено в
`run_stats.json`, и такой файл нельзя молча оценивать как IMU-позу. Для
`--output-frame imu` требуется проверенная матрица `T_imu_rect`: camera→IMU.
Выход тогда `T_wb = T_wc @ inv(T_imu_rect)`.

`--mode rgbd_gyro` дополнительно использует гироскоп для вращения и prior.
Требуются корректные `T_imu_rect` и `mav0/imu0/data.csv`, непрерывный охват
выбранного интервала, rad/s, согласованные часы. Акселерометр в оптимизацию
этого варианта не поступает. Вычитание среднего gyro первых двух секунд
сохраняет старую предпосылку неподвижного начала; это нужно проверить на данных.
Пропуски IMU внутри интервала ограничены `--rgbd-gyro-max-gap-ms` (default 20 мс).

`run_stats.json` сохраняет режим, источник depth, RGB/gray, систему координат,
noise-модель и её статус assumed, sensor metadata и CPU-preflight. Manifest,
uncertainty, диапазон, sync policy и RGB/gray входят в идентичность новых
RGB-D кэшей. Dump треков использует `invd_prior`/`depth_ok`; стерео также
сохраняет прежние `invd_stereo`/`stereo_ok`. Новые depth-файлы не называются
стереонаблюдениями.

## Проверенная граница готовности

CPU unit/integration проверки охватывают prepare→preflight, timestamps,
единицы, дырки/границы глубины, integrity/cache, RGB→gray, реальный `load()`,
инициализацию патчей и depth prior в BA на CPU tensors. Это подтверждает
реализацию интерфейса и арифметики. Полный GPU-проход SP/CT3→LEAP,
качество на M3DGR/Scout и параметры шума на реальном сенсоре не измерялись.

## Повторная depth вдоль треков (13.11, opt-in)

`--rgbd-depth-observations tracked` добавляет метрическое измерение в каждой
доступной наблюдаемой координате трека, включая точки без depth на старте.
Обычный `birth` сохраняет прежнюю модель и нужен для парного сравнения.
Цветовой режим и SuperPoint/CT3 при этом не меняются: SP штатно одноканальный,
CT3 может получать настоящий RGB через уже существующий `--image-channels rgb`.

Для TerraSentia глубина уже записана ZED SDK: CPU читает и проверяет карту,
затем выбирает её пиксели. Нового запуска стереосети для каждой точки нет.
Пропуски и depth на смешанных границах остаются пропусками, визуальный трек
из-за этого не удаляется. Nearest-pixel sampling не достраивает карту.

Измерение Z относится к **текущей целевой камере j**. Геометрия преобразует
исходный 3D луч точки из i в j; residual по обратной Z имеет якобианы по обеим
позам и исходной inverse depth. Новая строка добавляется в общий BA до Schur.
Простое присваивание Z_j в переменную Z_i неверно при движении камеры.
Один и тот же point/target-frame не получает несколько depth-факторов из-за
повторных визуальных рёбер. Self-edge пропускается: birth prior уже учитывает
то же измерение исходного кадра.

Фактор применяется только к принятому визуальному наблюдению с валидной depth
и положительной предсказанной Z. Существующие visibility/common/geometry gates
сохраняются; дополнительный Huber задаётся в единицах предполагаемого sigma.
Это не независимый детектор смены поверхности/окклюзии: ошибочно принятый CT3
трек внутри другого листа всё ещё может дать ошибочное метрическое наблюдение.
Корреляции соседних depth и погрешность координат трекера пока не моделируются.

Параметры:

```text
--rgbd-depth-observations tracked
--track-depth-cache-frames 32
--track-depth-huber-sigma 3
--dump-track-depth                    # необязательно: история snapshots
```

Пример — дополнение к прежней RGB-D команде, не разрешение GPU-запуска.
Кеш карт ограничен указанным числом CPU-кадров. Новая геометрия использует
устройство текущего BA. Перенос координат на CPU и чтение карт могут влиять
на задержку; производительность целого метода не измерялась.

В `track_depth_latest.npz` записываются source/target frame и timestamps,
`point_id`, текущий pixel `xy`, `observed_z_m` из записи, `predicted_z_m`
геометрии, precision и отдельные статусы наличия depth, принятия визуального
ребра, уникальности и принятия depth-фактора. Кандидат depth в пикселе
отброшенного наблюдения не означает измерение той же физической точки.
`birth_depth_available` позволяет находить точки, получившие depth позже.
`track_depth_summary.json` и run_stats содержат текущие счётчики и пик кеша.
С `--dump-track-depth` сохраняется последняя версия snapshots каждого prediction
в `track_depth/frame_*.npz`; без этого флага постоянно хранится только latest.
Launcher `tools/terrasentia/run_prepared.py` прикладывает эти файлы к ClearML.
Визуальные caches сохраняют прежнюю идентичность: новая политика меняет backend,
а не изображения, queries или сырые CT3-наблюдения.

Поддерживаются registered `rgbd` и `rgbd_gyro`. Legacy `--dump-ba-every`/его
replay не моделирует новый residual и с tracked-режимом отклоняется;
для диагностики используются новые snapshots. Полная интеграция с RGB-D IMU
по-прежнему не добавлена этим изменением.

Проверки CPU: analytic pose/source-depth Jacobians против независимых perturbations
через матричную экспоненту; фактический BA против полного dense normal solve;
появление depth после рождения точки, движение камеры по Z, пропуски,
видимость, повторные рёбра, робастный вес, bounded cache и воспроизводимые
snapshots. Проверены legacy RGB-D hooks/BA и input preflight. Нового полного
SP/CT3 GPU-прогона с этой политикой пока нет; улучшение скорости/формы не заявляется.

## Совместный визуально-инерциальный граф (opt-in)

`--graph-imu-config /path/to/imu-sidecar.json` включает отдельный GTSAM 4.3
fixed-lag backend с raw pixel/depth/IMU факторами и состояниями pose, velocity,
bias и gravity. Sidecar явно задаёт recorded gyro/accel в SI, timestamps,
`T_imu_cam`, offset и nominal noise. Этот вариант не комбинируется с отдельным
`--rotation-imu-config` или gyro-track weighting. Наличие IMU не означает
проверенную калибровку; bias/time offset нельзя подбирать по GT.

С 22.11.2026 inverse depth новой точки инициализируется из source depth либо,
при её отсутствии, из target depth: target optical Z back-project → source
camera → inverse source Z. Source bearing остаётся фиксированным; повторного
измерения/factor при инициализации не добавляется. При невозможной геометрии
точка ожидает валидное метрическое наблюдение, вместо случайной глубины.

Используется iSAM2 Dogleg `SEARCH_EACH_ITERATION` (начальный радиус 1,
wildfire threshold 0). Каждый update проверяет finite nonlinear objective (относительный допуск 1e-5) из `getISAM2Result`, все внутренние depths и состояния. Ошибка
завершает граф без публикации непроверенного pose/patch результата; продолжать
тот же rejected graph нельзя. Export clipping depth удалён: он скрывал
расходимость внутреннего logρ. Диагностика сохраняет objective before/after,
logρ range, source/target seed counts и marginalization counts в
`graph_imu_iterations.jsonl`/`graph_imu_summary.json`. Допуск 1e-5 — инженерная
проверка шага инкрементального solver, не модель шума. Каждое положительное
изменение objective учитывается в `small_increase_steps` и
`max_relative_increase`; NaN/Inf и больший рост по-прежнему завершают граф.

Эта правка стабилизирует оптимизацию; её наличие не доказывает улучшение
APE или скорости. Исторические GPU-результаты до правки остаются отдельными
экспериментами. Точный capture входов для CPU replay включается только через
`VIO_GRAPH_CAPTURE_DIR`; по умолчанию дополнительные NPZ не записываются.
