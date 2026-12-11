# Совместный прототип: визуальная covariance + динамика gyro

Направление обосновано: ошибка visual и ошибка gyro входят в одну оценку общих
поз и точек. Первый CPU-прототип работает и проверен на синтетике, но **выигрыш
на реальном M3ED не получен**. Более сложная модель bias сама по себе не помогает.

## Что объединено в коде

- Raw визуальные наблюдения и 3D landmarks. `metric3d` переносит covariance
  `[u,v,rho]` через Jacobian в полную 3D covariance. Каждое измерение входит один
  раз; missing depth не удаляет трек. Есть fallback к исходному pixel/depth factor
  при слишком большой относительной неопределённости rho.
- Полные SO(3) gyro factors с camera/body extrinsics, интерполяцией body bias
  внутри camera interval и right-local measurement covariance. Bias uncertainty
  не прибавляется повторно: она остаётся в совместных состояниях.
- Constant / random walk / smooth bias. Smooth — Gaussian process с начальным
  bias/rate и интегрируемым rate random walk плюс bias diffusion.
- Интерфейс экспортированных affine dynamics `db/dt=A*b+c` с корректным
  discretization/process covariance; optional per-sample measurement noise Q.
  Scope/provenance и causal availability проверяются при загрузке/prefix.

Это механизмы, вдохновлённые [MAC-VO](https://arxiv.org/html/2409.09479v2) и
[LBDU-VIO](https://arxiv.org/html/2609.39125v1), не воспроизведение их сетей.
MAC-VO использует обученную covariance и depth-product model; у нас first-order
inverse-depth approximation. LBDU использует trained nonlinear dynamics и полный
IMU; у нас smooth prior / интерфейс локальной линеаризации. Не обучали сети и
не запускали GPU. Коррелированный дрейф всех треков остаётся отдельной проблемой.

## Синтетика: 240 оценок

12 seeds × 4 случая × 5 моделей, 7 кадров / 3 с. Внешняя визуальная covariance
известна генератору; oracle dynamics — тоже известная динамика генератора, не
обучение. Все 240 оценок прошли ограничения сходимости/rank/bounds.

| Случай | Вариант | Position RMSE, м | Rotation RMSE, ° |
|---|---|---:|---:|
| Систематическая ошибка gyro | Visual | 0,02712 | 0,2842 |
| То же | Joint, известная covariance | 0,01516 | 0,1378 |
| Шумные/неоднородные visual tracks | Joint, одинаковая covariance | 0,03830 | 0,3664 |
| То же | Joint, известная covariance | 0,02375 | 0,2247 |
| Шум visual + меняющийся bias | Visual | 0,04052 | 0,4361 |
| То же | Joint, известная covariance | 0,02406 | 0,2269 |
| То же | Joint, oracle dynamics | 0,02375 | 0,2247 |
| Общий согласованный visual shift | Visual | 0,04402 | 1,1394 |
| То же | Joint, известная covariance | 0,03117 | 1,0239 |

Вес по корректной anisotropic covariance помогает; common visual shift
компенсируется существенно хуже независимого шума. На 3 с oracle dynamics лишь
немного лучше constant bias — это не доказательство пользы neural ODE.

## M3ED: результат отрицательный

8 сохранённых raw окон по 1,32 с; максимум 24 landmarks, 160 function evaluations.
Нейросетевые confidence отсутствуют: используются явные номинальные covariance.
GT читает отдельный evaluator после завершения всех fits. Одна SE3 alignment
на каждом окне, scale = 1. Нет новой inference, полного маршрута или accel VIO.

Для таблицы фиксированы 6 окон, на которых сошёлся исходный CPU visual:
201, 301, 501, 751, 901, 971. Все числа ниже используют ровно эти окна.

| Вариант | Допущено из 8 | APE на общих 6 окнах, м |
|---|---:|---:|
| Сохранённый native visual seed | 8 | 0,29905 |
| CPU pixel/depth visual | 6 | 0,61532 |
| Metric3D visual | 7 | 0,95692 |
| Metric3D + SO3, fixed bias | 7 | 1,00148 |
| Metric3D + SO3, constant bias | 6 | 0,99984 |
| Pixel/depth + SO3, constant bias | 6 | 0,66101 |
| Metric3D + SO3, RW / smooth | 4 / 4 | — |
| Pixel/depth + SO3, smooth | 3 | — |

Основная grid была задана до оценки. После отрицательного результата отдельно
добавлен контроль pixel/depth + SO3: он сохраняет исходный visual likelihood,
разделяя изменение visual и gyro factors. Noise parameters не подбирались по GT.
Этот контроль ухудшает APE на 7,4% против CPU visual, поэтому общий выигрыш
не заявляется. Маленький выигрыш на пересечении только трёх оставшихся окон
не используется как headline.

Визуальная часть регрессирует уже без gyro. Изменились и нелинейный residual
3D registration, и группировка robust loss, поэтому точная причина пока не
изолирована. Номинальная inverse-depth Gaussian model не равна обученной
метрической covariance MAC-VO. В real cache относительная sigma rho примерно
6–9% в медиане; first-order covariance нельзя автоматически считать точной.

## Что дальше

Сохранять исходный pixel/depth likelihood как контроль; учиться калибровать
визуальную covariance по реальным ошибкам треков и проверять интервалы на
отложенных последовательностях. Для gyro нужны независимая калибровка и данные
для обучения/проверки dynamics. Лишь затем сравнивать trained predictions с
constant bias при одинаковой визуальной части. Пока не добавлять больше свободы
bias без наблюдаемости: короткие окна дают проблемы сходимости.

Команда: `python -m tools.joint_heading.metric_replay --input packet.npz
--config tools/joint_heading/metric-so3.example.json --mode bias --out NEW_DIR`.
SO3 пока offline: старый scalar heading readiness runner специально отклоняет
эту конфигурацию. Nominal GN covariance заморожена по gyro noise при исходном
bias/gain и не является калиброванным posterior.
