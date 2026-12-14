# Customer Churn: de los datos al servicio en producción

Proyecto de MLOps para una empresa de telecomunicaciones: un modelo que estima
la probabilidad de que un cliente se dé de baja, servido como API REST, con
pipeline de CI/CD, despliegue en un servidor Linux, monitoreo del servicio y
control de drift de los datos.

```
git push → GitHub Actions → pytest → docker build → GHCR → docker pull
         → servidor Linux → docker compose up -d → API + Prometheus + Grafana
```

**Qué hay en este repositorio**

| Etapa | Contenido | Tag |
|---|---|---|
| 1 | EDA, pipeline de preprocesamiento, entrenamiento y comparación de modelos, DVC + DagsHub, MLflow Model Registry | `entrega-1` |
| 2 | API con FastAPI + Pydantic, tests, Docker y Docker Compose | `entrega-2` |
| Final | CI/CD, GHCR, despliegue en Linux, logs estructurados, métricas, drift, runbook | `entrega-final`, release `v1.0.0` |

## Índice

1. [El problema](#1-el-problema)
2. [El dataset](#2-el-dataset)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Modelos, entrenamiento y MLflow/DagsHub](#4-modelos-entrenamiento-y-mlflowdagshub)
5. [Tests](#5-tests)
6. [La API: `/health`, `/predict` y `/metrics`](#6-la-api-health-predict-y-metrics)
7. [Docker y Docker Compose](#7-docker-y-docker-compose)
8. [CI/CD con GitHub Actions y GHCR](#8-cicd-con-github-actions-y-ghcr)
9. [Despliegue en un servidor Linux](#9-despliegue-en-un-servidor-linux)
10. [Observabilidad: logs, health y métricas](#10-observabilidad-logs-health-y-métricas)
11. [Monitoreo de drift](#11-monitoreo-de-drift)
12. [Trazabilidad de punta a punta](#12-trazabilidad-de-punta-a-punta)
13. [Decisiones de diseño](#13-decisiones-de-diseño)
14. [Limitaciones conocidas](#14-limitaciones-conocidas)
15. [Por si algo no anda](#15-por-si-algo-no-anda)
16. [Evidencias, documentación y entregas](#16-evidencias-documentación-y-entregas)

---

## 1. El problema

Es una clasificación binaria supervisada: la variable a predecir es `Churn`
(Yes/No). El modelo devuelve la **probabilidad** de que el cliente abandone el
servicio, y de ella se derivan una clase (`CHURN`/`NO_CHURN`) y un nivel de
riesgo (`LOW`, `MEDIUM`, `HIGH`).

La métrica prioritaria es el **recall de la clase Churn**. Lo más caro para el
negocio son los falsos negativos: si la empresa no actúa sobre un cliente que ya
pensaba irse, lo pierde. Un falso positivo, en cambio, cuesta poco (una llamada
de retención a alguien que se iba a quedar igual).

## 2. El dataset

| Archivo | Qué es |
|---|---|
| `data/raw/customer_churn_historical.csv` | Histórico: 7.043 clientes, 21 columnas, con `Churn`. **Versionado con DVC** (en Git solo está el puntero `.dvc`; el contenido vive en DagsHub). |
| `data/production/customer_churn_current.csv` | Lote de "producción": 2.500 clientes, sin `Churn`. Provisto por la cátedra; se usa para el análisis de drift. |
| `data/scoring/scoring_batch.csv` | Lote de 100 clientes sin etiqueta, con las mismas columnas que recibe la API. Provisto por la cátedra. |

Cosas a tener en cuenta del histórico:

- `customerID` es solo un identificador: se saca de las features a propósito.
- `TotalCharges` tiene 26 valores vacíos en el original. No se tocan al cargar:
  se imputan por la mediana dentro del pipeline de preprocesamiento.
- `SeniorCitizen` (0/1) se trata como **categórica**: entre esos valores no hay
  una relación de orden que tenga sentido.

## 3. Estructura del repositorio

```
.
├── .github/workflows/ci-cd.yml   # pipeline: tests → build → GHCR → release
├── app/                          # la API
│   ├── main.py                   #   endpoints, middleware de trazabilidad
│   ├── schemas.py                #   contratos de entrada/salida (Pydantic)
│   ├── model_loader.py           #   carga el modelo desde el Model Registry
│   ├── risk.py                   #   probabilidad → LOW / MEDIUM / HIGH
│   ├── logging_config.py         #   logs JSON estructurados
│   └── metrics.py                #   métricas Prometheus
├── src/                          # etapa 1: datos, features, entrenamiento
│   ├── data/                     #   carga y split
│   ├── features/                 #   pipeline de preprocesamiento
│   ├── training/                 #   train.py, register_model.py
│   └── evaluation/               #   métricas
├── monitoring/
│   ├── prometheus.yml, alerts.yml
│   ├── grafana/                  #   datasource y dashboard provisionados
│   └── drift/                    #   reporte de drift con Evidently
├── tests/                        # pytest (63 tests)
├── docs/                         # despliegue, runbook, observabilidad, drift, evidencias
├── reports/drift/                # reportes HTML de Evidently + resumen
├── data/                         # raw (DVC), production, scoring
├── notebooks/Analisis_Exploratorio.ipynb
├── Dockerfile, docker-compose.yml
├── requirements.txt              # entrenamiento (etapa 1)
├── requirements-api.txt          # lo que va en la imagen de la API
├── requirements-test.txt         # api + herramientas de test
├── requirements-drift.txt        # Evidently
└── .env.example                  # plantilla de variables (sin secretos)
```

## 4. Modelos, entrenamiento y MLflow/DagsHub

Requisitos: **Python 3.12** (también sirve 3.11), Git y Docker. No uses 3.13 ni 3.14: `numpy==2.0.2` no tiene binarios para esas versiones, intenta compilarse desde el código fuente y falla.

### Preparar el entorno y traer los datos

```bash
git clone https://github.com/NicolasGOlmos/Laboratorio_Mineria_De_Datos.git
cd Laboratorio_Mineria_De_Datos
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-test.txt
```

El dataset histórico está en DVC. Para bajarlo hay que configurar una vez las
credenciales del remote de DagsHub (el token se guarda en la configuración
**local** de DVC, nunca en el repo):

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <usuario_dagshub>
dvc remote modify origin --local password <token_dagshub>
dvc pull
```

(Cómo se versionó originalmente: `dvc add data/raw/customer_churn_historical.csv`,
commit del `.dvc` y `dvc push`. El `.csv` no se sube a Git.)

### Split, entrenamiento y comparación

```bash
python -m src.data.split_data        # 80/20, seed=42, estratificado por Churn
```

El split es reproducible (misma semilla, mismo resultado), y está verificado en
`tests/test_data.py`. Para entrenar hay que apuntar a MLflow en DagsHub:

```powershell
# PowerShell
$env:MLFLOW_TRACKING_URI="https://dagshub.com/<usuario>/<repo>.mlflow"
$env:MLFLOW_TRACKING_USERNAME="<usuario_dagshub>"
$env:MLFLOW_TRACKING_PASSWORD="<token_dagshub>"
python -m src.training.train
```

```bash
# bash
export MLFLOW_TRACKING_URI="https://dagshub.com/<usuario>/<repo>.mlflow"
export MLFLOW_TRACKING_USERNAME="<usuario_dagshub>"
export MLFLOW_TRACKING_PASSWORD="<token_dagshub>"
python -m src.training.train
```

Esas variables no persisten entre sesiones de terminal. Se entrenan 6 configuraciones, cada
una logueada en MLflow con parámetros, métricas (`accuracy`, `precision`,
`recall`, `f1`, `roc_auc`) y el pipeline completo (preprocesamiento + modelo)
como artefacto.

### Resultados (conjunto de prueba)

| Run | Familia | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| `baseline-dummy` | baseline | 0.6217 | 0.2853 | 0.2876 | 0.2865 | 0.5146 |
| `logreg-l2-balanced` | lineal | 0.7211 | 0.4812 | 0.7231 | 0.5779 | 0.8117 |
| `logreg-l2-C0.1` | lineal | 0.7211 | 0.4812 | 0.7231 | 0.5779 | 0.8119 |
| **`rf-100-depth6`** | **árbol** | **0.7232** | **0.4842** | **0.7419** | **0.5860** | 0.8011 |
| `rf-300-depth10` | árbol | 0.7573 | 0.5352 | 0.6129 | 0.5714 | 0.8052 |
| `rf-300-depth-none` | árbol | 0.7544 | 0.5295 | 0.6263 | 0.5739 | 0.8034 |

### Modelo elegido

**`rf-100-depth6`**: `RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced")`.
Tiene el **mayor recall** (0.7419), que es la métrica prioritaria, y además el
F1 más alto; su ROC-AUC está a la par del resto. Los Random Forest de 300
árboles ganan en accuracy y precision pero pierden recall, y ese intercambio no
conviene a este caso de negocio. Todos los modelos superan ampliamente al
baseline (recall 0.29 → 0.74), así que las variables sí tienen poder predictivo.

### Registrar el modelo

```bash
python -m src.training.register_model --run-id <RUN_ID_DE_rf-100-depth6>
```

Registra el modelo como **`customer-churn-classifier`** en el Model Registry de
MLflow (DagsHub), con los tags `source_run_id` y `source_experiment_id` para
reconstruir de qué run salió. Los experimentos se ven en
`https://dagshub.com/<usuario>/<repo>.mlflow`.

> **Versión de MLflow.** Se usa `mlflow==2.16.2` a propósito (fijada en
> `requirements.txt`): el servidor MLflow de DagsHub todavía no soporta bien el
> mecanismo de "Logged Models" de MLflow 3.x. Por eso `train.py` loguea el
> modelo con `artifact_path="model"`. La API usa `mlflow-skinny==2.16.2`.

## 5. Tests

```bash
python -m pytest tests/ -q -W ignore
```

Son **63 tests**. Cubren: split reproducible y sin fuga entre train y test,
preprocesamiento, métricas, contrato y validación de la API, umbrales de riesgo,
carga del modelo (con y sin modelo disponible), logs y `request_id`, `/metrics`,
y la simulación de drift.

- Los tests de la API **no necesitan internet ni credenciales**: entrenan un
  modelo chico, lo registran en un MLflow local (sqlite, en carpeta temporal) y
  la API lo carga de ahí igual que de DagsHub.
- **10 tests de la etapa 1 necesitan el dataset**: hay que correr `dvc pull`
  antes (el CI lo hace).
- Una condición del pipeline: **si los tests fallan, no se construye ni se
  publica ninguna imagen**.

## 6. La API: `/health`, `/predict` y `/metrics`

Servicio FastAPI. Documentación interactiva (Swagger) en `/docs`.

### `GET /health` (readiness)

Responde **200** solo si el servicio puede predecir, y **503** si no tiene
modelo cargado. Es lo que consulta el healthcheck de Docker, por eso un servicio
sin modelo queda marcado `unhealthy`.

```json
{
  "status": "ok",
  "model_name": "customer-churn-classifier",
  "model_version": "1",
  "run_id": "03346ceea2b64e2d9b73fb37df5e18a1",
  "git_commit": "d9960bd",
  "dataset_version": "178571792c566f067e3d16b5fb913026"
}
```

Con el modelo caído devuelve `503` y `"status": "degraded"`.

### `POST /predict`

Recibe las características de **un** cliente (ver `app/schemas.py`):

```json
{
  "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0,
  "Partner": "Yes", "Dependents": "No", "tenure": 1,
  "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85, "TotalCharges": 29.85
}
```

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @cliente.json
# PowerShell: curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@cliente.json"
```

```json
{
  "prediction": "CHURN",
  "probability": 0.6105,
  "risk_level": "HIGH",
  "model_version": "1",
  "request_id": "830caf3c-edd3-43d8-99c0-881f7638bd1f"
}
```

| Campo | Qué es |
|---|---|
| `prediction` | `CHURN` o `NO_CHURN` (corte en probabilidad 0.5) |
| `probability` | Probabilidad de churn, entre 0 y 1 |
| `risk_level` | `LOW` (< 0.30), `MEDIUM` (0.30 a 0.60) o `HIGH` (≥ 0.60) |
| `model_version` | Versión del modelo del Registry que respondió |
| `request_id` | Identificador único de la llamada, para trazar |

La entrada se valida con Pydantic **antes** de llegar al modelo: los campos
categóricos solo aceptan los valores que existen en el dataset, `tenure` y
`MonthlyCharges` no pueden ser negativos, y faltar un campo obligatorio es un
error. `TotalCharges` y `customerID` son opcionales (`customerID` solo sirve
para trazabilidad y no influye en la predicción).

| Código | Cuándo |
|---|---|
| 200 | Predicción correcta |
| 422 | Entrada inválida (campo faltante, valor fuera de lista, número negativo…) |
| 503 | El modelo no está disponible |
| 500 | Falló la inferencia. La respuesta trae un mensaje genérico y el `request_id`; **el detalle técnico queda solo en los logs** |

### `GET /metrics`

Métricas en formato Prometheus (ver [sección 10](#10-observabilidad-logs-health-y-métricas)).
No contienen datos de clientes.

## 7. Docker y Docker Compose

`Dockerfile`: imagen `python:3.12-slim`, instala solo `requirements-api.txt`,
copia `app/` y arranca con `uvicorn`. Recibe dos argumentos de build,
`GIT_COMMIT` y `DATASET_VERSION`, que quedan expuestos en `/health`.

`docker-compose.yml` define tres servicios:

| Servicio | Imagen | Puerto en el host |
|---|---|---|
| `api` | `${API_IMAGE}` (o se construye local) | `8000` (`HOST_PORT`) |
| `prometheus` | `prom/prometheus:v2.55.1` | `127.0.0.1:9090` (solo local) |
| `grafana` | `grafana/grafana-oss:11.3.0` | `127.0.0.1:3000` (solo local) |

### Variables de entorno

Se leen de un archivo `.env` (plantilla: `.env.example`). El `.env` está en
`.gitignore` y en `.dockerignore`: **nunca se sube al repo ni entra a la imagen**.

| Variable | Qué es |
|---|---|
| `MLFLOW_TRACKING_URI` | URL del MLflow de DagsHub (`https://dagshub.com/<usuario>/<repo>.mlflow`) |
| `MLFLOW_TRACKING_USERNAME` | Usuario de DagsHub |
| `MLFLOW_TRACKING_PASSWORD` | Token de DagsHub (no la contraseña) |
| `MODEL_NAME` | `customer-churn-classifier` |
| `MODEL_VERSION` | Versión a cargar. Vacío = la última. **En un despliegue conviene fijarla.** |
| `HOST_PORT` | Puerto de la API en el host (por defecto 8000) |
| `API_IMAGE` | Imagen a usar. En el servidor: `ghcr.io/nicolasgolmos/laboratorio_mineria_de_datos:<tag>` |
| `LOG_LEVEL` | `DEBUG`, `INFO` (por defecto), `WARNING` o `ERROR` |
| `GRAFANA_ADMIN_PASSWORD` | Contraseña de `admin` en Grafana. **Obligatoria.** |

### Levantar todo en local

```bash
cp .env.example .env            # PowerShell: copy .env.example .env  (y completar los valores)
docker compose up -d --build
docker compose ps
curl http://localhost:8000/health
```

Cuando el modelo carga bien, el log muestra `model_loaded` y la API queda
`healthy`. Para apagar: `docker compose down`. En local el build no recibe el
hash del commit ni el del dataset salvo que se pase `GIT_COMMIT`; las imágenes
construidas por el CI sí los traen.

## 8. CI/CD con GitHub Actions y GHCR

Workflow: `.github/workflows/ci-cd.yml`.

| Evento | Qué hace |
|---|---|
| Pull request a `main` | `test` y `docker` (construye la imagen, **no publica**) |
| Push a `main` | `test` → `docker` (construye y **publica**) |
| Push de un tag `v*` | lo anterior + `release` (crea la release en GitHub) |

Los tres jobs:

1. **`test`**: checkout → Python 3.12 → instala dependencias → `dvc pull` del dataset con secretos → `pytest`.
2. **`docker`** (`needs: test`, así que los tests son una compuerta): calcula `GIT_COMMIT` y `DATASET_VERSION` (el md5 del `.dvc`), construye con Buildx y, si no es un PR, publica en GHCR.
3. **`release`** (solo en tags `v*`): `gh release create` con notas generadas.

**Imagen:** `ghcr.io/nicolasgolmos/laboratorio_mineria_de_datos`

| Tag | Cuándo se publica | Para qué |
|---|---|---|
| `sha-<7 caracteres>` | siempre que se publica | identifica el commit exacto |
| `1.0.0` y `1.0` | al empujar el tag `v1.0.0` | versión explícita |
| `latest` | en `main` y en tags de versión | comodidad (no usar en producción) |

Para desplegar se usa un **tag explícito** (`sha-…` o `1.0.0`), no `latest`.
El paquete es público: se puede bajar sin login.

**Secretos del repositorio** (Settings → Secrets and variables → Actions):
`DAGSHUB_USER` y `DAGSHUB_TOKEN`, usados solo para el `dvc pull` del CI. El
publicado en GHCR usa el `GITHUB_TOKEN` automático.

**Flujo de trabajo:** cada cambio va en una rama, entra por Pull Request, el CI
tiene que estar en verde y recién ahí se mergea a `main`.

**Publicar una versión:**

```bash
git tag v1.0.0
git push origin v1.0.0
```

## 9. Despliegue en un servidor Linux

Se probó en una VM de **Azure** (Standard B2ls v2: 2 vCPU, 4 GiB de RAM, Ubuntu
Server 24.04 LTS) con **Docker Engine + Compose** (sin Kubernetes). La imagen no se
construye en el servidor: se descarga de GHCR.

Guía completa, paso a paso (instalar Docker, configurar el `.env`, login a GHCR si
el paquete fuese privado, firewall): **[`docs/despliegue.md`](docs/despliegue.md)**.

Resumen de la primera vez:

```bash
git clone https://github.com/NicolasGOlmos/Laboratorio_Mineria_De_Datos.git churn && cd churn
cp .env.example .env && nano .env && chmod 600 .env
docker compose pull
docker compose up -d --no-build
docker compose ps
curl http://localhost:8000/health
```

**Actualizar a una versión nueva:** cambiar el tag de `API_IMAGE` en el `.env` y
```bash
docker compose pull && docker compose up -d --no-build
```
y confirmar en `/health` que `git_commit` es el esperado. **Rollback:** volver al tag anterior.

Operación diaria (`ps`, `logs`, `down`, `restart`, cómo detectar problemas):
**[`docs/runbook.md`](docs/runbook.md)**.

## 10. Observabilidad: logs, health y métricas

Detalle y consultas: **[`docs/observabilidad.md`](docs/observabilidad.md)**.

**Logs JSON con `request_id`.** Una línea por evento, en la salida estándar
(`docker compose logs api`). Cada request recibe un `request_id` (el que mande
el cliente en `X-Request-ID`, validado, o uno nuevo) que vuelve en el header de
la respuesta, en el body de `/predict` y en todos sus logs. Eventos:
`request_started`, `inference`, `request_finished`, `model_loaded`,
`model_load_failed`, `model_unavailable`, `inference_failed`. **No se
registran datos del cliente.** Los sondeos a `/health` y `/metrics` van a nivel DEBUG
para no tapar lo importante.

**Health.** `/health` (200 / 503) alimenta el healthcheck de Docker.

**Métricas con Prometheus + Grafana.** `/metrics` expone tráfico por ruta y
código, latencia (histograma), predicciones por clase y riesgo, tiempo de
inferencia, si el modelo está cargado y la versión en producción. Prometheus las
consulta cada 15 s y Grafana muestra el dashboard **"Churn API - operacion"**.
Los puertos de Prometheus y Grafana solo escuchan en `127.0.0.1`: en el
servidor se acceden por túnel SSH.

### Cómo detectar los tres problemas

| Problema | Cómo se ve |
|---|---|
| **Servicio caído** | `docker compose ps` (`unhealthy`/`Exited`); `up{job="churn-api"} == 0` en Prometheus; alerta **ApiCaida**; panel "API" en rojo |
| **Modelo no cargado** | `/health` en 503; `churn_model_loaded == 0`; alerta **ModeloNoCargado** |
| **Errores HTTP** | Panel "Requests por código HTTP" y "% errores 5xx"; alerta **ErroresServidorAltos** (> 5 % por 5 min); en logs `grep request_finished \| grep -E '"status_code": (4\|5)[0-9]{2}'` |
| **Latencia** | Panel "Latencia de /predict (p50/p95/p99)"; alerta **LatenciaPredictAlta** (p95 > 500 ms por 5 min); header `X-Process-Time-Ms`; `latency_ms` en los logs |

Las alertas se ven en Prometheus (`/alerts`); no hay Alertmanager, así que no
envían mensajes.

## 11. Monitoreo de drift

Con **Evidently** se compara el dataset histórico (referencia) contra lotes
actuales, variable por variable. Es un análisis aparte del monitoreo del
servicio: aquel mira la salud de la API, este la de los **datos** que entran al
modelo. Análisis completo, con interpretación y acción recomendada:
**[`docs/drift.md`](docs/drift.md)**.

```bash
pip install -r requirements-drift.txt
python monitoring/drift/drift_report.py
```

Genera en `reports/drift/` tres reportes HTML y un resumen.

| Lote | Columnas con drift | Drift del dataset |
|---|---|---|
| Control (histórico apartado, sin cambios) | 0 de 19 | no |
| **Producción real** (`customer_churn_current.csv`) | **10 de 19 (52.6 %)** | **sí**, por poco (umbral 50 %) |
| Simulado (cambios controlados) | 4 de 19 | no |

**Lectura técnica resumida.** En el lote real, `MonthlyCharges` (media 67.71 →
80.30) y `tenure` (35.3 → 26.2 meses) derivan, y la proporción de clientes sin
internet baja de 22.6 % a 11.4 %, lo que se refleja a la vez en `InternetService`
y en los seis servicios adicionales: **diez columnas, pero tres causas**. El
control (sin falsas alarmas) y el lote simulado (detecta justo lo modificado)
validan al detector.

**Acción razonada, sin reentrenamiento automático:** mantener el modelo en
producción, confirmar con quien provee los datos que el cambio es real, medir el
efecto en la mezcla de riesgo (panel de Grafana) y evaluar el recall de Churn
cuando haya etiquetas. Se reentrena solo si el recall cae de forma sostenida, y
con toda la trazabilidad (nueva versión de datos en DVC, nuevo run en MLflow,
nueva versión en el Registry, despliegue por el CI/CD y `MODEL_VERSION` fijo).

## 12. Trazabilidad de punta a punta

Dada una predicción, se puede reconstruir todo lo que la produjo:

| Dato | Dónde | Lleva a… |
|---|---|---|
| `request_id` | respuesta, header y logs | los eventos de esa llamada |
| `model_version` | respuesta de `/predict` y `/health` | la versión en el Model Registry |
| `run_id` | `/health` | el run de MLflow: parámetros, métricas y split |
| `git_commit` | `/health` | el código exacto (commit) |
| `dataset_version` | `/health` | el md5 del dataset en DVC |
| tag de la imagen (`sha-…`, `1.0.0`) | GHCR | el commit que la construyó |

El modelo del Registry tiene el tag `source_run_id`, el dataset está versionado
en DVC y los hitos están marcados con tags de Git (`entrega-1`, `entrega-2`,
`entrega-final`, `v1.0.0`).

## 13. Decisiones de diseño

- **El modelo sale del Model Registry, no de un archivo**, así la API queda atada
  al modelo y al run reales; cambiar de modelo es registrar otra versión.
- **Se carga una sola vez, al arrancar**: la versión que responde queda fija
  mientras el servicio esté arriba.
- **Si el modelo no carga, la API igual levanta** y lo declara: `/health` en 503
  y healthcheck en `unhealthy`, en lugar de caerse en bucle sin explicar nada.
- **No se exponen errores internos**: el detalle de una excepción va a los logs,
  al cliente le llega un mensaje controlado con el `request_id`.
- **`mlflow-skinny` en la imagen**: la API solo es cliente de MLflow.
- **Tres archivos de dependencias** (`api`, `test`, `drift`), para que la imagen
  de producción lleve lo mínimo.
- **Umbrales de riesgo** 0.30 y 0.60 (`app/risk.py`), alineados con priorizar el
  recall. El corte de la clase queda en 0.5 (el de `.predict()` por defecto).
- **Etiquetas de métricas por plantilla de ruta**, nunca con la URL cruda ni con
  datos del cliente.
- **Sin secretos en el repo ni en la imagen**: todo entra por variables de entorno
  o por secretos de GitHub.
- **Versiones de imagen y de modelo explícitas** en el servidor, para poder
  reproducir y volver atrás.

## 14. Limitaciones conocidas

- **Si DagsHub no está disponible al arrancar**, la API queda degradada hasta
  que se reinicie el servicio (el modelo se carga una sola vez).
- **Un único contenedor y un único servidor**: sin balanceo ni alta disponibilidad.
- **Sin HTTPS ni autenticación en la API**: el acceso se limita con el firewall
  de la nube. `/metrics` está en el mismo puerto público que la API.
- **El contenedor corre como root** (no se definió un usuario no privilegiado), y
  pertenecer al grupo `docker` en el servidor equivale a ser administrador.
- **Sin Alertmanager**: las alertas se ven en Prometheus pero no notifican.
- **Retención de 7 días** de métricas, en un volumen local.
- **El drift se analiza a mano** y sobre un lote provisto: la API no guarda las
  entradas de `/predict` (a propósito, para no registrar datos personales). El
  drift no equivale a pérdida de calidad: eso requiere etiquetas reales.
- El umbral de decisión (0.5) y los de riesgo son una decisión de negocio y no se
  calibraron con costos reales.

## 15. Por si algo no anda

- **`ModuleNotFoundError: No module named 'src'`**: corré los módulos desde la
  raíz con `python -m`.
- **`pytest` falla con `FileNotFoundError ... customer_churn_historical.csv`**: falta `dvc pull`.
- **`dvc pull` falla con `cannot import name '_DIR_MARK'`**: `pathspec` es muy
  nuevo; `requirements.txt` fija `pathspec==0.11.2`.
- **`pip install` falla compilando `numpy` (o `pyarrow`)**: tu Python es 3.13 o 3.14. Creá el entorno con 3.12: `py -3.12 -m venv .venv` (Windows) o `python3.12 -m venv .venv` (Linux/macOS).
- **Los tests fallan al importar mlflow con un error de SQLAlchemy**: tenés
  SQLAlchemy 2.1; `requirements-test.txt` la deja en 2.0.x.
- **`MlflowException: Unable to find a logged model...`**: versión de MLflow; tiene
  que ser `2.16.2`, no 3.x (hay que volver a entrenar).
- **Las variables de MLflow "se olvidan"**: no persisten entre terminales. `uvicorn`
  tampoco lee el `.env` (eso lo hace Docker Compose).
- **`/health` da 503 o `/predict` da 503**: el modelo no cargó. Mirar
  `docker compose logs api | grep model_load_failed`: token mal copiado, URI
  incorrecta, modelo inexistente o falta de salida a internet.
- **`port is already allocated`**: el 8000 está ocupado (un `uvicorn` abierto u otro
  contenedor). Cerrarlo o cambiar `HOST_PORT`.
- **`docker compose` falla con `GRAFANA_ADMIN_PASSWORD`**: es obligatoria; definirla en el `.env`.
- **Docker Desktop: `Virtual Machine Platform not enabled`**: activarla (PowerShell
  como administrador: `Enable-WindowsOptionalFeature -Online -FeatureName VirtualMachinePlatform`)
  y reiniciar; si pide virtualización, activarla en la BIOS.
- **Prometheus muestra el target `churn-api` en DOWN**: la imagen de la API es
  anterior a `/metrics`; usar un tag nuevo en `API_IMAGE`.

## 16. Evidencias, documentación y entregas

**Evidencias** (en [`docs/evidencias/`](docs/evidencias/)):

| Captura | Qué demuestra |
|---|---|
| [`release-v1.0.0.png`](docs/evidencias/release-v1.0.0.png) | Release `v1.0.0` generado por el workflow |
| [`ghcr-tags.png`](docs/evidencias/ghcr-tags.png) | Imagen publicada en GHCR con tags `1.0.0`, `1.0`, `latest` y `sha-…` |
| [`cargado-desde-ghcr.png`](docs/evidencias/cargado-desde-ghcr.png) | API corriendo con la imagen descargada desde GHCR |
| [`despliegue-linux.png`](docs/evidencias/despliegue-linux.png) | Servicio corriendo en la VM Linux con `docker compose ps` |
| [`prediccion-desde-vm.png`](docs/evidencias/prediccion-desde-vm.png) | `/predict` ejecutado desde la VM |
| [`prueba-usuario-externo.png`](docs/evidencias/prueba-usuario-externo.png) | Acceso a la API desde fuera de la VM |
| [`caso-sano.png`](docs/evidencias/caso-sano.png) | `/health` con el modelo cargado (200) |
| [`degradado.png`](docs/evidencias/degradado.png) | `/health` con el modelo no disponible (503) |
| [`monitoreo-server.png`](docs/evidencias/monitoreo-server.png) | Monitoreo del servidor |
| [`prometheus-up.png`](docs/evidencias/prometheus-up.png) | Target de la API en UP en Prometheus |
| [`grafana-tablero-local.png`](docs/evidencias/grafana-tablero-local.png) | Dashboard de Grafana en el stack local |
| [`grafana-tablero-vm.png`](docs/evidencias/grafana-tablero-vm.png) | Dashboard de Grafana sobre la VM |
| [`alerta-api-caida-1.png`](docs/evidencias/alerta-api-caida-1.png), [`alerta-api-caida-2.png`](docs/evidencias/alerta-api-caida-2.png) | Alerta `ApiCaida` al caer el servicio |

La carpeta también conserva las capturas de la Entrega 2 (tests, Docker, `/health`, `/predict`, reproducibilidad).

**Documentación:**

| Documento | Contenido |
|---|---|
| [`docs/despliegue.md`](docs/despliegue.md) | Instalación y despliegue en el servidor Linux, actualización y rollback |
| [`docs/runbook.md`](docs/runbook.md) | Comandos de operación y detección de problemas |
| [`docs/observabilidad.md`](docs/observabilidad.md) | Logs, health, métricas, dashboards y alertas |
| [`docs/drift.md`](docs/drift.md) | Análisis de drift con Evidently, interpretación y acción |

**Entregas:**

| Tag | Qué contiene |
|---|---|
| `entrega-1` | EDA, pipeline, modelos, DVC y MLflow |
| `entrega-2` | API, tests, Docker y Compose |
| `entrega-final` | Todo lo anterior + CI/CD, GHCR, despliegue, observabilidad, drift y runbook |
| `v1.0.0` | Release del servicio, con imagen `1.0.0` en GHCR |
