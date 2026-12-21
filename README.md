# ДЗ 2. MLOps для AetherGrid

Логистическая регрессия из ДЗ 1 предсказывает, будет ли средняя скорость поездки ниже 25 км/ч. [AetherGrid на Kaggle](https://www.kaggle.com/datasets/shanza30/aethergrid-smart-mobility-data-50k) содержит 50 000 синтетических поездок и распространяется по CC0.

| Проверка | Результат |
| --- | --- |
| Тест, 10 000 поездок | F1 **0,6876**, accuracy **80,54%** |
| Кросс-валидация, 5 фолдов | F1 **0,6884** при `C=0.03` и **0,6881** при `C=0.1` |
| API в Minikube | 302 запроса, один намеренный ответ 422, ни одного 5xx |
| Grafana, контрольный прогон | p95 **9,40 мс**, доля ошибок **0,33%** |
| Дрейф | Сработал сигнал по трафику и погоде |

## Метрики

**Grafana 13.4.0 и Prometheus 3.17.0** — запросы, p95 задержки, доля ошибок и PSI по признакам. Число запросов на панели оценивается по точкам сбора Prometheus.

![Дашборд Grafana с метриками контрольного прогона](docs/grafana.png)

**MLflow 3.18.2 · Compare.** Сравниваю параметры и метрики трёх запусков. Для двух значений `C` показаны результаты кросс-валидации, для модели из ДЗ 1 — результаты теста.

![Таблица сравнения параметров и метрик трёх запусков MLflow](docs/mlflow-compare.png)

**MLflow · Artifacts.** Открываю сохранённый отчёт `metrics.json` с тестовыми метриками и матрицей ошибок. В том же запуске доступен файл модели `model.joblib`.

![Сохранённая модель и отчёт с метриками во вкладке Artifacts](docs/mlflow-artifacts.png)

## Запуск

Нужны Python 3.11, Docker, Minikube, kubectl и Helm. DVC 3.67.1 восстанавливает данные и модель из `bootstrap/dvc`, затем пересчитывает метрики и регистрирует запуски в локальной базе MLflow.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DVC_SITE_CACHE_DIR="${TMPDIR:-/tmp}/aethergrid-dvc"
dvc pull
dvc repro
dvc metrics show
mlflow server --backend-store-uri sqlite:///.mlflow/tracking.db --host 127.0.0.1 --port 15000
```

В [MLflow](http://127.0.0.1:15000) выбираю **Model training → Runs**. В отдельном терминале разворачиваю API и мониторинг:

```bash
minikube start -p aethergrid --driver=docker --container-runtime=containerd --keep-context
docker buildx build --provenance=false --output type=docker,dest=/tmp/aethergrid-api.tar -t aethergrid-api:2 .
minikube -p aethergrid image load /tmp/aethergrid-api.tar
kubectl --context aethergrid apply -f k8s/aethergrid.yaml
kubectl --context aethergrid rollout status deploy/aethergrid
sh k8s/monitoring/install.sh
```

Открываю порты в отдельных терминалах:

```bash
kubectl --context aethergrid port-forward svc/aethergrid 18080:8000
kubectl --context aethergrid -n aethergrid-monitoring port-forward svc/grafana 13000:80
```

[Grafana](http://127.0.0.1:13000/d/aethergrid/aethergrid-c2b7-monitoring-modeli) использует логин `admin`. Получаю пароль командой:

```bash
kubectl --context aethergrid -n aethergrid-monitoring get secret grafana \
  -o jsonpath='{.data.admin-password}' | base64 -d
```

После первых сборов метрик запускаю `python smoke.py`. Логи прогнозов доступны через `kubectl --context aethergrid logs deploy/aethergrid`.

## Переобучение

Каждые 100 прогнозов сравниваю распределения входных признаков с обучающей выборкой. Если PSI одного признака достигает 0,25 в двух окнах подряд, проверяю, нужно ли переобучение. Второе окно помогает отсеять разовый всплеск.

Связываю прогноз с фактической скоростью по ID запроса. Ещё один повод проверить модель — F1 ниже 0,64 на 500 новых размеченных поездках. Сравниваю кандидата с текущей моделью на более позднем тесте и логирую результаты в MLflow. Разворачиваю новый тег при росте F1 без ухудшения задержки и доли ошибок. При регрессии возвращаю предыдущий тег.
