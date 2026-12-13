# Monitoreo de drift de datos (Evidently)

## Que se mide y por que

El modelo se entreno con una foto del pasado (el dataset historico). Si los
clientes que llegan a `/predict` empiezan a verse distintos, las predicciones
pueden perder calidad **sin que ningun error HTTP lo avise**: la API responde
200 y los logs estan limpios. Los dashboards de Prometheus/Grafana miran la
salud del SERVICIO; el drift mira la salud de los DATOS que entran al modelo.

Se compara una **referencia** (lo que el modelo vio) contra un **lote
actual** (lo que llega), variable por variable, con tests estadisticos de
Evidently (`DataDriftPreset`).

## Como se generaron los datos de la prueba

No hay un lote de produccion real, asi que se simulo. El dataset historico se
divide con semilla fija (42) en tres partes **disjuntas**, para no comparar un
dato contra si mismo:

| Parte | Filas | Uso |
|---|---|---|
| Referencia | 4225 | Lo que "conoce" el modelo |
| Control | 1409 | Sin cambios: debe NO detectar drift (descarta falsas alarmas) |
| Produccion simulada | 1409 | Con cambios controlados (abajo) |

Cambios aplicados al lote simulado (`monitoring/drift/simulacion.py`):

- `tenure` multiplicado por 0.5 (clientes con la mitad de antiguedad).
- `MonthlyCharges` multiplicado por 1.25 (cargos 25 % mas altos).
- Contratos `Month-to-month`: de 52 % a 75 %.
- `TotalCharges` recalculado como `tenure * MonthlyCharges`, para que sea
  coherente con los cambios anteriores.

Reproducir (con el dataset bajado por DVC):

    pip install -r requirements-drift.txt
    python monitoring/drift/drift_report.py

Salida en `reports/drift/`: `drift_control.html`, `drift_simulado.html`
(reportes interactivos de Evidently), `resumen.json` y `resumen.md`.

## Resultados

| Lote | Columnas con drift | Drift del dataset |
|---|---|---|
| Control (sin cambios) | 0 de 19 (0 %) | no |
| Simulado (con cambios) | 4 de 19 (21.1 %) | no |

Variables con drift en el lote simulado:

| Variable | Test | Puntaje | Umbral |
|---|---|---|---|
| `tenure` | Wasserstein normalizada | 0.9405 | 0.1 |
| `MonthlyCharges` | Wasserstein normalizada | 0.7342 | 0.1 |
| `TotalCharges` | Wasserstein normalizada | 0.4798 | 0.1 |
| `Contract` | Jensen-Shannon | 0.1482 | 0.1 |

Las otras 15 variables quedaron por debajo del umbral (puntaje maximo 0.0283).

## Interpretacion tecnica

**Los tests.** Para variables numericas se usa la distancia de Wasserstein
normalizada: mide cuanto hay que "mover" una distribucion para convertirla en
la otra, en unidades de la dispersion de la referencia. Para categoricas, la
distancia de Jensen-Shannon, que compara las proporciones de cada categoria.
En ambos casos el puntaje va de 0 (identicas) hacia valores mas altos, y
Evidently marca drift cuando supera 0.1.

**El control valida el detector.** En el lote sin cambios ninguna variable
supero el umbral; el puntaje mas alto fue 0.0456 (`MonthlyCharges`). Eso da el
orden de magnitud del "ruido de muestreo": diferencias de 0.01 a 0.05 aparecen
por azar. Los puntajes del lote simulado (0.15 a 0.94) estan claramente por
encima, asi que no son ruido.

**El detector acerto exactamente en lo que se modifico.** Marco las tres
variables que se alteraron (`tenure`, `MonthlyCharges`, `Contract`) y no marco
ninguna de las otras 15. `TotalCharges` tambien deriva, pero no es una senal
independiente: es consecuencia de las otras dos, porque se recalculo a partir
de ellas. En la practica son **tres fuentes de drift, no cuatro**.

**Contract es la mas sutil.** Su puntaje (0.148) esta cerca del umbral aunque
la proporcion de contratos mes a mes paso de 52 % a 75 %: las variables
categoricas con pocas categorias producen puntajes Jensen-Shannon mas bajos
para el mismo cambio. Por eso no conviene comparar puntajes entre tipos de
variable, solo contra su propio umbral.

**El indicador global no alcanza.** Evidently declara "drift del dataset"
cuando mas del 50 % de las columnas derivan; aca derivo el 21.1 %, asi que el
indicador global dice "no". Sin embargo hay cambios grandes en variables
centrales del negocio. Hay que leer el detalle por variable y no quedarse con
el resumen. (Cuanto pesan `tenure`, `Contract` y `MonthlyCharges` en las
predicciones debe confirmarse con la importancia de variables del modelo de la
Entrega 1; no se asume aca.)

## Que NO dice este analisis

- **Drift no es degradacion.** Que las entradas cambien no prueba que el modelo
  acierte menos; solo avisa que opera fuera de lo que vio. Para saber si
  empeoro hacen falta las etiquetas reales (quien se fue de verdad), que en
  produccion llegan con demora.
- **Los datos son simulados.** Demuestra que el mecanismo detecta cambios
  conocidos y no da falsas alarmas; no mide el drift real de un negocio.
- **Test por variable, sin correccion por multiples comparaciones:** con 19
  variables, alguna podria cruzar el umbral por azar. El control (0 de 19)
  sugiere que el umbral es razonable para este tamano de muestra.

## Accion recomendada (decision humana, no automatica)

El drift **no dispara un reentrenamiento automatico**. Reentrenar sin revisar
puede empeorar las cosas: si el cambio se debe a un error en la fuente de
datos, el modelo nuevo aprenderia de datos defectuosos; ademas, sin etiquetas
no hay forma de comprobar que el modelo nuevo sea mejor. El procedimiento es:

1. **Descartar un problema de datos.** Revisar si el cambio es real o un error
   (campo mal cargado, unidades distintas, valores nulos, cambio de formato en
   el sistema que envia los datos). Es la causa mas frecuente y la mas barata
   de corregir.
2. **Mirar el efecto en las predicciones.** En Grafana, el panel "Predicciones
   por nivel de riesgo" muestra la mezcla LOW/MEDIUM/HIGH en el tiempo. En el
   escenario simulado (clientes nuevos, con contratos mes a mes y cargos mas
   altos) se esperaria un corrimiento hacia riesgo mas alto; si ese corrimiento
   aparece, el drift esta afectando las salidas.
3. **Medir contra la realidad cuando haya etiquetas.** Cuando se conozca que
   clientes se fueron, evaluar el modelo actual sobre esos datos recientes
   (las mismas metricas de la Entrega 1) y comparar con las de entrenamiento.
4. **Decidir segun el resultado:**

| Situacion | Accion |
|---|---|
| El drift es un error de datos | Corregir la fuente; no tocar el modelo |
| Drift real, pero las metricas se mantienen | Documentar y seguir monitoreando |
| Drift real y las metricas empeoran de forma sostenida | Reentrenar de forma controlada (abajo) |
| Drift fuerte sin etiquetas para evaluar | Revisar con el responsable del negocio y aumentar la frecuencia de monitoreo |

5. **Si se reentrena, mantener la trazabilidad del proyecto:** nueva version
   del dataset en DVC, nuevo run en MLflow, nueva version registrada en el
   Model Registry, comparacion contra la version actual y, recien entonces,
   despliegue por el pipeline de CI/CD fijando `MODEL_VERSION`. El rollback es
   volver a la version anterior en el `.env` y reiniciar el servicio.

## Limitaciones y trabajo futuro

- Hoy **no se guardan los datos de entrada de `/predict`** (a proposito: los
  logs no incluyen datos personales). Para medir drift real en produccion habria
  que guardar una muestra de las entradas de forma controlada y anonimizada, con
  la autorizacion que corresponda; el script ya acepta cualquier CSV con las
  mismas columnas.
- El reporte se corre a mano. En produccion se programaria de forma periodica
  (por ejemplo semanal) y se exportaria un indicador a Prometheus para alertar.
- Umbral y tests son los que trae Evidently por defecto; se podrian calibrar
  con el comportamiento historico del negocio.
