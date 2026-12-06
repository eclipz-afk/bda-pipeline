# Прогноз оттока абонентов на 30 дней

Пайплайн оценивает риск ухода абонента по истории CDR, обращениям в поддержку и телеметрии. Обучение и проверка выполнены на синтетических данных TDG уровня SM.

Метка `churn` равна 1, если дата ухода из `reference/churn_truth.csv` попадает в интервал `[T, T + 30 дней)`. На дату `T` абонент ещё не ушёл и имеет CDR за предыдущие 30 дней. Дата ухода и постфактум-поле `retention_contact` исключены из признаков.

## Запуск

Установите Python 3.12 и зависимости. Для скачивания витрины нужен доступ к Google Drive remote из `.dvc/config`.

```bash
python -m pip install -r requirements.txt
dvc pull
python train.py --config config.json
```

DVC хранит версию `data/features.parquet`, а Git — указатель `data/features.parquet.dvc`, код, конфиги и описание проверки. Для обновления витрины из исходного архива используйте `python prepare_features.py --archive /path/to/generated_data.zip`, затем `dvc add data/features.parquet` и `dvc push`. Локальные настройки OAuth задаются через `dvc remote modify --local`. [Авторизация DVC в Google Drive](https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive)

### Docker Compose

При первом запуске создайте локальный `.env` с двумя случайными паролями. Имена переменных перечислены в `.env.example`. Файл `.env` исключён из Git.

```bash
python -c "from pathlib import Path; from secrets import token_hex; Path('.env').open('x').write('POSTGRES_PASSWORD=' + token_hex(24) + '\nGRAFANA_DB_PASSWORD=' + token_hex(24) + '\n')"
```

После загрузки витрины запустите три сервиса.

```bash
docker compose up --build
```

`pipeline` записывает файлы и публикует метрики и скоры в PostgreSQL. После обучения Grafana читает их под отдельной ролью с правами `SELECT`. Дашборд доступен на [localhost:3000](http://localhost:3000/d/churn-30d). База доступна внутри сети Compose и хранит данные в томе.

При смене паролей в `.env` обновите пароли ролей `churn` и `churn_reader` в существующей базе. `infra/postgres/init.sql` применяется при создании пустого тома.

После первого запуска выполните повтор из другого окна PowerShell. Команды проверяют, что используется тот же каталог артефактов.

```powershell
$before = (Get-Content artifacts/metrics.json -Raw | ConvertFrom-Json).artifacts.model
docker compose run --rm pipeline
if ($LASTEXITCODE -ne 0) { throw "Pipeline failed" }
$after = (Get-Content artifacts/metrics.json -Raw | ConvertFrom-Json).artifacts.model
if ($before -ne $after) { throw "Artifact directory changed" }
$after
```

### CI

```bash
python -m pytest -q
docker compose config --quiet
docker build -t bda-churn:ci .
```

GitHub Actions выполняет эти проверки на каждом push и pull request. Тесты строят маленькую синтетическую витрину и работают без доступа к Drive.

## Данные и оценка

CDR агрегируются по абоненту. Обращения добавляют число тикетов и долю тем о качестве связи, а телеметрия — среднюю долю ошибок узлов. Признаки рассчитываются на `[T − 30 дней, T)`. Для CDR проверяется время поступления, в обращениях используется время создания. У обращений и телеметрии нет отдельного поля времени поступления.

Train и validation получены стратифицированным разбиением 80/20 внутри среза **31 октября 2025 года**. Test отложен на **30 ноября 2025 года**. Когорты по ключам абонентов не пересекаются. Оба окна меток покрыты исходными данными и не пересекаются.

В `config.json` заданы пути, срезы, seed и параметры моделей. `seed` и `model_threads` задают общие значения по умолчанию. Явные `random_state` и `n_jobs` в разделе конкретной модели имеют приоритет. Пороги определяются по F1 на validation, модель — по ROC-AUC там же.

## Результаты

Проверенный запуск в Docker использует 614 185 строк. Train содержит 246 759 абонентов, validation — 61 690, test — 305 736. На test ушли 3 556 абонентов (1,16%).

| Модель | ROC-AUC test | AP test | Precision test | Recall test | F1 test |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0,68425** | **0,10282** | 0,16418 | **0,25112** | **0,19855** |
| Random Forest | 0,67697 | 0,10051 | **0,20200** | 0,18166 | 0,19129 |

XGBoost выбран по ROC-AUC на validation (0,62894) с порогом 0,04506. Он нашёл 893 из 3 556 случаев ухода на test. Низкий recall ограничивает применение модели для удержания.

Quality gate пройден. Он требует ROC-AUC ≥ 0,60 и AP ≥ 1,05 × долю оттока на validation. Для диагностики отслеживаем ROC-AUC, AP, precision, recall и Brier. Сигнал для расследования — провал gate, recall ниже 0,60 или ухудшение Brier относительно прогноза постоянной базовой частоты. Эти сигналы оцениваются на срезах с уже созревшими метками.

| Артефакт | Содержимое |
|---|---|
| `artifacts/metrics.json` | Метрики, порог, quality gate, хеш входа и ссылки на файлы запуска |
| `artifacts/runs/<hash>/model.joblib` | Модель, обученные преобразования, признаки и порог |
| `artifacts/runs/<hash>/test_scores.csv` | Фактический отток, скор и прогноз по каждому абоненту на test |

[Схема архитектуры](architecture.md)
