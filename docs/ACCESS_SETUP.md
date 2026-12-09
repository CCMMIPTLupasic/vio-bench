# Доступы и окружение

Обновлено 09.12.2026. Основной организационный репозиторий: [CCMMIPTLupasic/vio-bench](https://github.com/CCMMIPTLupasic/vio-bench). Он публичный; для обычного clone GitHub token не нужен. Исторический upstream — [yahigz/robotics-vio-test](https://github.com/yahigz/robotics-vio-test).

## Чтение кода и CPU-оценка

Для чтения документации, JSON/CSV и Git не нужны Colab, ClearML или MCP. Окружение оценщика задаёт корневой pixi.toml:

```bash
pixi install
pixi run test-eval
```

Docker нужен для соответствующих baseline-контейнеров. Наличие адаптера не означает наличия данных, весов или готового runtime всех экспериментальных вариантов; см. [воспроизводимость](research/REPRODUCIBILITY.md).

## ClearML

Если конкретный запуск использует ClearML, настрой credentials штатным clearml-init или Colab Secrets в своём окружении. Не добавляй clearml.conf, API keys, SSH keys или значения токенов в Git, логи и source archives. Существующая авторизация для чтения результатов не означает, что новый job уже запущен или разрешён.

В историческом Colab notebook используются имена CLEARML_API_ACCESS_KEY, CLEARML_API_SECRET_KEY, CLEARML_API_HOST, CLEARML_WEB_HOST и CLEARML_FILES_HOST. Значения задаются пользователем для своего workspace. Проверяй поведение конкретной версии notebook перед исполнением.

## Colab и GitHub

[Инструкция DBA-Fusion](RUN_COLAB.md) относится к историческому notebook. Он может содержать прежний REPO_URL и GITHUB_TOKEN flow: выбери правильный commit/ветку и проверь ячейку clone. Для публичного git clone token не требуется; если всё же используется приватный fork, достаточно отдельного read-only repository token через штатные Secrets.

Подключение MCP зависит от текущей среды и проверяется фактически. Старые команды конкретного агента или запись сервера в конфигурации не доказывают, что браузерная сессия или GPU доступны сейчас.

## Вычисления и данные

Перед новым benchmark фиксируются задача, вариант, данные, исполнитель и границы времени/ресурсов. Во время текущей документационной правки GPU не использовался. Сырые датасеты переиспользуются в общем хранилище исполнителя; большие оригиналы не скачиваются на ноутбук только ради просмотра метаданных.

Устаревшие статусы running, старые grant-записи KG и описанная в notebook команда не заменяют актуального состояния job. Подробнее — [контракт исследования](research/REPRODUCIBILITY.md).
