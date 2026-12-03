# Воспроизведение опыта с масштабом M3ED

## Повторить подтверждённый результат 10,35 → 4,46 м

В распакованном [комплекте](m3ed-scale-replay.zip) уже есть оба файла поз. Для четырёх основных режимов откройте [команды](REPLAY.txt). Из самого каталога исследования повторить основной результат можно так:

```sh
python anchor_replay.py results/historical/lk-tracker/m3ed-full/gyro_online/heading/traj_tum.txt results/physical-phases/n240-w15-phase0.csv corrected.tum --center-reference --charge-cpu --matched results/historical/lk-tracker/m3ed-full/gyro_online/heading/matched_position_eval.txt
```

Команда печатает 13 обновлений и 4,455423 м на 1191 метке. Таблицы всех штатных прогонов пересчитываются `historical_replay.py`, `cadence_replay.py` и `endpoint_replay.py`. График и статистика чётности строятся `plot_historical.py`. Для переноса на Park/Rosario выполните `transfer_replay.py /path/to/FoundationVIO-Pi3X-K-scale-CSV.zip`.

## Применить готовые измерения к сохранённому SP+LK

В каталоге полного запуска нужны файлы `gyro_online/heading/traj_tum.txt` и `gyro_online/heading/matched_position_eval.txt`. Для этого расчёта достаточно Python и NumPy. Команды выполняются из каталога `scale-anchor`.

```sh
python target_replay.py \
  /path/to/native_lk_e0b9/lk-tracker/m3ed-full/gyro_online/heading \
  results/cost/graph-600-every1-r1.csv foundation-archive.csv scores.csv
```

Для отдельного физически разреженного прогона с 240 точками используйте готовый файл `results/cost/graph-240-every5-r1.csv`.

```sh
python anchor_replay.py /path/to/heading/traj_tum.txt results/cost/graph-240-every5-r1.csv corrected.tum \
  --matched /path/to/heading/matched_position_eval.txt
```

В первой строке `target_replay.py` выводит исходную APE и число меток GT. У нужного запуска ориентир 10,351381 м на 1191 метке. Скрипт проверяет согласованность временных меток, поз и системы координат с сохранённым файлом оценки. В `scores.csv` сравниваются редкие стереоизмерения, архивные измерения FoundationVIO и режим с обоими источниками. Значение `stride=5` соответствует одному измерению FoundationVIO за 9 с. В смешанном режиме стерео работает каждые 1,8 с.

Для одного варианта с сохранением исправленного TUM используйте следующую команду.

```sh
python anchor_replay.py /path/to/heading/traj_tum.txt foundation-archive.csv hybrid.tum \
  --stereo results/cost/graph-600-every1-r1.csv --stride 5 --lag 1.8 \
  --matched /path/to/heading/matched_position_eval.txt
```

## Заново получить измерения стерео

Модуль ректификации лежит в соседнем каталоге `../scripts/stereo_rect.py`. Здесь он использует калибровку конкретной последовательности из HDF5. Проверенная среда использует Python 3.12. Версии библиотек указаны в `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python check_synthetic.py
python fetch_frames.py car_forest_tree_tunnel work/graph.h5 --layout graph
python sparse_anchors.py work/graph.h5 stereo.csv
```

Одна запись читается частичными HTTP-запросами. Для графового режима нужны около 1,9 ГБ стереоизображений. Файл с эталонными позами используется при оценке. Вход оценщика движения содержит изображения, калибровку и угловые скорости. Чтобы физически обрабатывать только 0,36 с за каждые 9 с, добавьте к вызову `sparse_anchors.py` параметры `--window 3 --every 25`. Точки между двумя концами окна в этом режиме проходят три шага по 120 мс.

Для проверки нативного LK на 25 Гц требуются промежуточные левые кадры.

```sh
python fetch_frames.py car_forest_tree_tunnel work/infill.h5 --layout intermediate
python sparse_anchors.py work/graph.h5 stereo-native.csv --infill work/infill.h5
```

## Полное сравнение с визуальным PnP и штатным gyro-heading

```sh
python stereo_odometry.py work/graph.h5 motions.npz --points grid --infill work/infill.h5
python window_scores.py motions.npz work/car_forest_tree_tunnel-pose_gt.h5 foundation-archive.csv run
python proxy_heading.py work/graph.h5 motions.npz work/car_forest_tree_tunnel-pose_gt.h5 \
  foundation-archive.csv /path/to/robotics-vio-test/tools/online_vio/heading.py run-heading
```

В опыте использован `heading.py` из ревизии `8cc1fcf32bcaac8ceeeff3e5fcfbd2202e2f5ad7`, SHA-256 файла `0602f11eca74a854e8a309496a1cef2712aa3f20561aff41afc34d67baf71997`. Код сохраняет траекторию до поправок, общие позиции GT и таблицы APE. Кадры 640×400. Шаг графа 0,12 с. Внешние контрольные поездки воспроизводятся с `fetch_frames.py --layout validation --bursts 16` и `sparse_anchors.py --stored-bursts`.

Файл `foundation-archive.csv` составлен из `01_Archive/03_Tunnel-M3ED/submap_scales.csv`. SHA-256 исходного ZIP составляет `4aa34f763126a6fca4724280a3454f5aada795e8f78569398b8b924`. Столбец `available_s` моделирует выдачу измерения по окончании окна. Открытая реализация экспортирует итоговое состояние оптимизации. Время фактической выдачи онлайн-измерений M3ED в нём отсутствует.

## Дополнительный контроль с SuperPoint

Для этого контроля нужны CPU PyTorch 2.15.0 и исходный SuperPoint ревизии `1fda796addba9b6f8e79d586a3699700a86b1cea`. SHA-256 файла `superpoint_v1.pth` равен `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e`. Используются координаты детектора. Код ниже удерживает метрические ориентиры от кадра рождения и решает PnP по активным трекам. Для сравнения с исторической BA по-прежнему нужны исходные позы сохранённого запуска. [Опубликованный SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork/tree/1fda796addba9b6f8e79d586a3699700a86b1cea)

```sh
python superpoint_control.py work/graph.h5 work/infill.h5 /path/to/SuperPointPretrainedNetwork sp.npz
python score_superpoint.py work/graph.h5 work/car_forest_tree_tunnel-pose_gt.h5 sp.npz \
  /path/to/robotics-vio-test/tools/online_vio/heading.py results foundation-archive.csv
```
