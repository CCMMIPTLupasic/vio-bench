# Методы и расположение кода

Срез 11.12.2026. «Есть адаптер», «получен результат» и «вариант переносимо лучше» — разные статусы. Исторический commit не означает слияние в `main`.

## Наш исследовательский контур

```mermaid
flowchart LR
    L[Левое изображение] --> SP[SuperPoint: координаты опор]
    SP --> CT[CoTracker3: треки и видимость]
    CT --> BA[Визуальные факторы и глубины точек]
    D[Метрическая глубина в пикселе] --> BA
    BA --> P[Движение камеры / body]
    G[Гироскоп: отдельный вариант] --> P
```

SuperPoint выбирает точки; в исследуемом фронтенде его дескрипторы не используются для CT3. CoTracker3 получает видео и запросы, а зарегистрированная optical-Z глубина служит инициализацией и inverse-depth факторами BA. Stereo SGBM и записанная ZED-depth — разные источники; их нельзя молча объединять в один baseline.

| Вариант | Что меняется | Граница интерпретации |
|---|---|---|
| SP+CT3 visual / RGB-D | Визуальный граф, метрические depth-опоры | Наличие depth не означает использование IMU |
| Birth depth | Измерение глубины при появлении точки | Может терять метрическую связь дальше по треку |
| Tracked / all depth | Повторная глубина в текущей координате принятого трека | Нужны согласованность поверхности и учёт корреляции |
| CT3 confidence (10.12, эксперимент) | Настраиваемый порог либо мягкий множитель `c**power` итогового робастного веса глубины | [Код и набор вариантов](../../tools/track_confidence/README.md); CPU-проверка интеграции, выигрыш APE ещё не измерен |
| Image-supported coordinate block (10.12, подготовка) | Ограниченная поправка координаты по патчу/LK внутри стандартного BA; глубина в выбранном пикселе; опциональная история image-offset | [Код и GPU-протокол](../../tools/track_coordinate/README.md); CPU-тесты, CUDA/APE не проверены; frozen GraphVIO и переиндексированные буферы не поддержаны |
| Late depth | Отбор поздних depth-наблюдений | Конкретная политика архивных прогонов; не общий синоним tracked |
| Gyro-heading H | Переориентация локального визуального шага по gyro-курсу | Сохраняет ошибку длины шага; не full-IMU VIO |
| Tight gyro, fixed / estimated bias | Gyro-факторы внутри оптимизации; bias фиксирован либо оценивается | Оценённый bias не автоматически физическая калибровка |
| Native joint pose/depth/bias (11.12) | Исходный LEAP Schur и SO(3) AHRS используют общие позы, обратные глубины и один 3D bias текущего окна | [Код и исходный runtime](../../tools/native_joint/README.md), [проверка M3ED/FoMo/Rosario/ROVER](2026-12-11-native-joint-pose-bias.md); без новых confidence-весов, акселерометра и полной маргинализации; общего выигрыша APE пока нет |
| Joint uncertainty reference (10.12, CPU) | Общие позы/точки, pixel/depth confidence, gyro-heading с bias random walk и опциональным gain; 7 с visual-output/shadow-калибровки | [Код и запуск](../../tools/joint_heading/README.md); ограниченный prefix BA, синтетические и saved-window проверки; локальная CPU APE проверена без подтверждённого прироста ([результаты](RESULTS.md)); native CUDA не проверена |
| Yaw/translation constraint | Ограничено подпространство добавленной gyro-поправки | На Park/Garden лучше старого H, на остальных перенос не подтвердился |
| LK depth / joint gate | CPU-LK проверяет соответствие CT3; joint отвергает и visual, и повторную depth-связь | Полная M3ED APE улучшилась, направление — нет |
| S1 scale replay | Первый допустимый stereo-chord задаёт замороженный gain будущих шагов | Выходная коррекция; не переоптимизация BA |
| C10 heading replay | К прошлому visual-heading с τ=10 с и пределом 0,1°/с | Эффективный компенсатор дрейфа, не оценка sensor bias |

Двухкадровая stereo-VO с поворотом из гироскопа — классическая схема. По прямому уточнению автора её не следует выдавать за новую авторскую методику; исследовательский вклад требует отдельного обоснования.

## Другие изученные методы

| Метод | Роль | Что доступно |
|---|---|---|
| OpenVINS / MSCKF | Фильтровый VIO baseline | Адаптеры и исторические ROVER/EuRoC результаты в `main` |
| ORB-SLAM3 | Оптимизационный mono/stereo-inertial baseline | Адаптеры в `main`; режим и число запусков обязательны в подписи |
| DBA-Fusion | Learned visual frontend + геометрия/IMU | Colab-адаптер в `main`; исследовалась слабая инициализация масштаба |
| LEAP-VO upstream | Контроль трекера и backend | Ветка device-sync содержит обёртку; модифицированный stereo-wrapper не равен unchanged upstream |
| SceneTracker / sparse DELTA | RGB-D трекинг с глубиной внутри frontend | [Изолированные CPU-адаптеры](../../tools/rgbd_trackers/README.md), входы и сырые треки; интеграция с native VIO ещё не выполнена |
| DynaVINS / VINS-Fusion | Классические альтернативы для динамичных сцен | Offline shims и раннеры в device-sync; нет свежей общей таблицы всех пяти записей |
| MASt3R-Fusion | Feed-forward геометрия + IMU, альтернативная линия | Конфиги и адаптер в device-sync; наличие кода не доказывает преимущество |
| VIGS-SLAM | Линия совместного VI-BA | Конфиги и адаптер в device-sync; в этом обзоре нет подтверждённого общего выигрыша |
| VGGT / Metric3D | Попытки стартового масштаба и замены metric depth | Конкретные ранние гипотезы в KG помечены refuted; не приговор всему классу сетей |
| Mamba2 вместо temporal-блока CT3 | Исследование ускорения | При T=12 незавёрнутые CPU-прототипы не дали выигрыша; дистилляция не проводилась |

Исторические метрики трёх baseline вынесены в [legacy-baselines.md](../legacy-baselines.md), чтобы garden_small/campus_small не смешивались с поздним garden_large.

## Где лежит код

Пути ниже проверены по деревьям Git, ссылки закреплены за commit.

| Commit / ветка | Содержимое |
|---|---|
| [45dcb48 / main](https://github.com/CCMMIPTLupasic/vio-bench/tree/45dcb48da6184511f7f1ea3dce9b3d0f4f958f7a) | OpenVINS, ORB-SLAM3, DBA-Fusion, общий eval |
| [c30a9ec / device-sync](https://github.com/CCMMIPTLupasic/vio-bench/tree/c30a9ecdafa6dce2dd8d847d979a40946fed10c5/methods) | Ранние LEAP-VO, DynaVINS, MASt3R-Fusion, VIGS-SLAM адаптеры |
| [d3c3587 / m3ed-direction](https://github.com/CCMMIPTLupasic/vio-bench/tree/d3c3587a0175a496b3ab89c29a82cc5e5f18ff2c/tools/online_vio) | OnlineHeading, генератор раннера, native LK и joint gate |
| [2b11bb7 / scale-anchor-transfer](https://github.com/CCMMIPTLupasic/vio-bench/tree/2b11bb72bf9d3a19d1aaba0fd8efd9a1df556bbc/tools/scale_anchor) | Stereo metric anchors, output-scale replay, README экспериментов |
| [1fed3be / depth-mechanisms](https://github.com/CCMMIPTLupasic/vio-bench/tree/1fed3bed42224254e7e47772b58cdca6ac427d7d/tools) | Late-depth, depth-source и neural-prior абляции, подготовка экспериментов |

**Пробел воспроизводимости:** поздние `frontends.py`, `temporal_depth.py`, RGB-D core и некоторые tight-gyro раннеры из рабочего комплекта VM не представлены полной текущей версией в проверенных опубликованных ветках. Генераторы опираются на отдельный архив исходников. Эта документация не выдаёт их за готовый end-to-end запуск из чистого clone. Порядок переноса — в [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
