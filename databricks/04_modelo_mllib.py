# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Modelo con Spark MLlib: ¿el llamado recibirá una sola oferta?
# MAGIC
# MAGIC **Proyecto final · Entrega final.** Sigue los pasos del laboratorio de la clase 10 con los datos del proyecto:
# MAGIC problema, variables y fuga de información, partición, línea base, dos modelos con `Pipeline`, validación
# MAGIC cruzada, evaluación y análisis de errores, MLflow, modelo guardado y tabla de predicciones. La parte de datos
# MAGIC y ética sigue la clase 11.
# MAGIC
# MAGIC Lee `plata_procesos` (notebook 02) y escribe las tablas `oro_modelo_*` y `oro_predicciones_oferta_unica`.
# MAGIC Todo usa la semilla 42, así que dos ejecuciones dan los mismos resultados.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import math
import time

import numpy as np

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import (Bucketizer, Imputer, OneHotEncoder, StandardScaler, StringIndexer,
                                VectorAssembler)
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

SEMILLA = 42   # en randomSplit, en los modelos y en CrossValidator

sql_databricks(f"CREATE VOLUME IF NOT EXISTS {CATALOGO}.{ESQUEMA}.modelos")
RUTA_MODELOS = (f"/Volumes/{CATALOGO}/{ESQUEMA}/modelos" if EN_DATABRICKS
                else os.environ.get("DNCP_MODELOS_LOCAL", "modelos"))
if EN_DATABRICKS:
    os.environ["SPARKML_TEMP_DFS_PATH"] = RUTA_MODELOS   # serverless: la caché interna de Spark ML va a un volumen

try:
    import mlflow
    mlflow.autolog(disable=True)   # cada ejecución se registra a mano, con sus parámetros y métricas
except Exception:
    mlflow = None

resultados = []   # una fila por modelo y conjunto evaluado
print("Modelos en:", RUTA_MODELOS, "· MLflow:", "disponible" if mlflow else "no disponible")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. El problema
# MAGIC
# MAGIC En las preguntas 2 y 6 se vio que 4 de cada 10 llamados reciben **una sola oferta**: no hubo competencia.
# MAGIC Es una de las banderas rojas más usadas en contrataciones públicas. Si se pudiera anticipar **al publicar el
# MAGIC llamado**, la entidad o el control podrían actuar mientras la convocatoria está abierta: difundir más,
# MAGIC revisar si el pliego es restrictivo o extender el plazo.
# MAGIC
# MAGIC El **momento de predicción** es la publicación del llamado. Solo se pueden usar los datos que se conocen ese
# MAGIC día: quién compra, qué compra, por qué modalidad, por cuánto y con qué plazo, más lo que pasó en años
# MAGIC anteriores. Las ofertas, las adjudicaciones y los contratos llegan después.

# COMMAND ----------

PLAN_ML = {
    "pregunta": "Al publicar un llamado, ¿recibirá una sola oferta? Sirve para priorizar el control preventivo "
                "de los llamados con poca competencia esperada, mientras la convocatoria sigue abierta.",
    "objetivo": "label = una_sola_oferta (1 si el llamado recibió exactamente una oferta, 0 si recibió dos o más). "
                "Clasificación binaria.",
    "variables": ["modalidad_grupo", "financiamiento_externo", "tipo_entidad", "tipo_compra", "mes",
                  "fin_de_anio", "log_monto", "sin_monto", "dias_convocatoria", "sin_plazo",
                  "ent_llamados_previos_log", "ent_tasa_unica_previa", "tasa_global_previa"],
    "riesgo_de_fuga": "Cantidad de oferentes, ofertas, adjudicaciones, contratos, montos adjudicados, desvío y "
                      "estado final del llamado: se conocen después de publicar (ver sección 2).",
    "linea_base": "La clase más frecuente (más de una oferta) y, como referencia, la tasa histórica de la entidad.",
    "metrica": "AUC (principal); F1, precisión y sensibilidad de la clase 'una sola oferta', exactitud y AUC-PR.",
    "particion": "Por fecha: se entrena con 2012-2023 y se prueba con 2024-2025. 2026 queda como llamados nuevos.",
}
for clave, valor in PLAN_ML.items():
    print(f"{clave:>15}: {valor}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Variables y fuga de información
# MAGIC
# MAGIC Una fila por **llamado publicado** (con modalidad). El objetivo existe solo si el llamado recibió al menos una
# MAGIC oferta; los de 2026 sin ofertas todavía se predicen igual, porque ese es el uso real.
# MAGIC
# MAGIC | Variable | Cómo se construye con Spark | Por qué se conoce al publicar |
# MAGIC |---|---|---|
# MAGIC | `modalidad_grupo` | La modalidad agrupada con `when`/`contains`. La Ley 7021/2022 reemplazó en 2024 el concurso de ofertas y la contratación directa por la menor cuantía: agruparlas evita que la prueba tenga modalidades que el entrenamiento no vio | La define el llamado |
# MAGIC | `financiamiento_externo` | Modalidades BID o Banco Mundial | La define el llamado |
# MAGIC | `tipo_entidad` | De plata (completado con `ref_entidades`) | Dato del comprador |
# MAGIC | `tipo_compra` | La parte estable de la categoría, antes del guion: Bienes, Servicios, Obras, Consultoría, Locación. En 2024 la DNCP cambió los nombres de las categorías: el 95 % de los llamados de 2024-2025 tiene una categoría que no existe antes, así que la categoría detallada no sirve para predecir el futuro | Lo define el llamado |
# MAGIC | `mes`, `fin_de_anio` | Mes de inicio de la convocatoria; noviembre o diciembre | Fecha del llamado |
# MAGIC | `log_monto`, `sin_monto` | `log1p` del monto estimado en guaraníes y marca de faltante | Monto estimado del llamado |
# MAGIC | `dias_convocatoria`, `sin_plazo` | Días entre inicio y cierre de la convocatoria | Plazo publicado |
# MAGIC | `ent_llamados_previos_log`, `ent_tasa_unica_previa` | Con una **ventana** por entidad: llamados y tasa de oferta única de la entidad en los **años anteriores** (suavizada hacia la tasa global) | Solo usa años cerrados |
# MAGIC | `tasa_global_previa` | Tasa de oferta única de todo el sistema el año anterior (`lag`) | Año cerrado |
# MAGIC
# MAGIC **Columnas descartadas por fuga de información** (contienen la respuesta o se conocen después de publicar):
# MAGIC
# MAGIC | Columna de plata | Motivo |
# MAGIC |---|---|
# MAGIC | `n_oferentes`, `oferentes_declarados`, `oferentes_listados`, `oferentes_en_ofertas` | Son la respuesta: de ellas sale el objetivo |
# MAGIC | `n_adjudicaciones`, `n_adjudicaciones_pyg`, `monto_adjudicado_pyg`, `n_contratos` | Se conocen al adjudicar, semanas después |
# MAGIC | `desvio_pct` | Usa el monto adjudicado |
# MAGIC | `estado_llamado` | Es el estado final del llamado (adjudicado, desierto, cancelado) |
# MAGIC
# MAGIC **Descartadas por otros motivos:** `ocid` y `entidad_id` (identificadores: el modelo memorizaría casos),
# MAGIC `entidad` (su historial ya entra por `ent_tasa_unica_previa`, que también sirve para entidades nuevas),
# MAGIC `modalidad` sin agrupar (cambió con la ley), `categoria` detallada (cambió de nombres en 2024),
# MAGIC `tramo_dias` (repite `dias_convocatoria`) y `anio`
# MAGIC (se usa para separar, no como variable: un árbol no puede extrapolar a años que no vio).

# COMMAND ----------

procesos = leer("plata_procesos").where(F.col("modalidad").isNotNull() & F.col("anio").between(2010, 2026))
m = F.col("modalidad")

base = (procesos
    .select("ocid", "anio", "entidad_id", "entidad", "tipo_entidad", "modalidad", "categoria",
            "monto_estimado_pyg", "dias_convocatoria", "fecha_inicio", "una_sola_oferta",
            "n_oferentes", "n_adjudicaciones", "estado_llamado")
    .withColumn("label", F.col("una_sola_oferta").cast("double"))
    .withColumn("entidad_clave", F.coalesce(F.col("entidad_id"), F.lit("(sin comprador único)")))
    .withColumn("modalidad_grupo",
                F.when(m.contains("subasta"), "subasta a la baja")
                 .when(m.contains("locación"), "locación de inmuebles")
                 .when(m.contains("excepción") | m.startswith("cve"), "excepción")
                 .when(m.contains("licitación"), "licitación pública")
                 .when(m.contains("selección") | m.contains("consultor"), "selección de consultores")
                 .when(m.contains("menor cuantía") | m.contains("concurso") | m.contains("directa")
                       | m.contains("comparación de precios"), "menor cuantía, concurso o directa")
                 .otherwise("otras"))
    .withColumn("financiamiento_externo", m.rlike("^(bid|bm|banco mundial)").cast("double"))
    .withColumn("categoria", F.coalesce(F.col("categoria"), F.lit("Sin dato")))
    .withColumn("tipo_compra", F.trim(F.split(F.col("categoria"), " - ").getItem(0)))
    .withColumn("tipo_compra", F.when(F.length("tipo_compra") <= 20, F.col("tipo_compra")).otherwise("Otros"))
    .withColumn("mes_num", F.month("fecha_inicio"))
    .withColumn("mes", F.coalesce(F.lpad(F.col("mes_num").cast("string"), 2, "0"), F.lit("sin dato")))
    .withColumn("fin_de_anio", F.coalesce(F.col("mes_num").isin(11, 12).cast("double"), F.lit(0.0)))
    .withColumn("log_monto", F.log1p("monto_estimado_pyg"))
    .withColumn("sin_monto", F.col("monto_estimado_pyg").isNull().cast("double"))
    .withColumn("dias_convocatoria", F.col("dias_convocatoria").cast("double"))
    .withColumn("sin_plazo", F.col("dias_convocatoria").isNull().cast("double")))

# Historial de la entidad: solo años anteriores (ventana que termina en la fila previa)
etiquetados = base.where(F.col("label").isNotNull())
por_anio = (etiquetados.groupBy("anio").agg(F.avg("label").alias("tasa_anio"))
            .withColumn("tasa_global_previa", F.lag("tasa_anio").over(Window.orderBy("anio"))))
por_entidad = (base.select("entidad_clave", "anio").distinct()
               .join(etiquetados.groupBy("entidad_clave", "anio")
                     .agg(F.count("*").alias("n"), F.sum("label").alias("u")),
                     ["entidad_clave", "anio"], "left")
               .fillna(0, subset=["n", "u"]))
previos = Window.partitionBy("entidad_clave").orderBy("anio").rowsBetween(Window.unboundedPreceding, -1)
historial = (por_entidad
             .withColumn("ent_llamados_previos", F.coalesce(F.sum("n").over(previos), F.lit(0)))
             .withColumn("ent_unicas_previas", F.coalesce(F.sum("u").over(previos), F.lit(0)))
             .select("entidad_clave", "anio", "ent_llamados_previos", "ent_unicas_previas"))

SUAVIZADO = 10   # una entidad con pocos llamados previos queda cerca de la tasa global del año anterior
dataset = (base
    .join(historial, ["entidad_clave", "anio"], "left")
    .join(F.broadcast(por_anio.select("anio", "tasa_global_previa")), "anio", "left")
    .withColumn("ent_llamados_previos_log", F.log1p("ent_llamados_previos").cast("double"))
    .withColumn("ent_tasa_unica_previa",
                ((F.col("ent_unicas_previas") + SUAVIZADO * F.col("tasa_global_previa"))
                 / (F.col("ent_llamados_previos") + SUAVIZADO)).cast("double"))
    .withColumn("conjunto", F.when(F.col("anio").between(2012, 2022), "entrenamiento")
                             .when(F.col("anio") == 2023, "validación")
                             .when(F.col("anio").between(2024, 2025), "prueba")
                             .when(F.col("anio") == 2026, "nuevos")
                             .otherwise("solo historial")))

guardar_tabla(dataset, "oro_modelo_dataset",
              comentario="Una fila por llamado publicado con las variables del modelo de oferta unica y su conjunto")
datos = leer("oro_modelo_dataset")
mostrar(datos.groupBy("conjunto").agg(F.count("*").alias("llamados"), F.count("label").alias("con_resultado"),
                                      F.round(F.avg("label") * 100, 1).alias("pct_una_oferta"),
                                      F.min("anio").alias("desde"), F.max("anio").alias("hasta"))
        .orderBy("desde"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Revisión de fuga: medir en lugar de suponer
# MAGIC
# MAGIC Como en la pausa A de la clase 10, un modelo rápido con y sin una columna muestra cuánto "sabe" de la respuesta.
# MAGIC `n_adjudicaciones` se conoce después y debería inflar el resultado. El plazo de la convocatoria es el caso
# MAGIC dudoso: se publica con el llamado, pero puede cambiar si se prorroga. Si agregarlo casi no cambia el AUC, no
# MAGIC está trayendo información del futuro y se conserva.

# COMMAND ----------

NUMERICAS_RAPIDO = ["log_monto", "ent_tasa_unica_previa", "ent_llamados_previos_log", "fin_de_anio"]


def auc_rapido(columnas):
    """Regresión logística mínima: entrena con 'entrenamiento' y mide el AUC en 'validación'."""
    tabla_ = datos.where(F.col("label").isNotNull() & F.col("conjunto").isin("entrenamiento", "validación"))
    for c in columnas:
        tabla_ = tabla_.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(0.0)))
    ensamblado = VectorAssembler(inputCols=columnas, outputCol="features").transform(tabla_)
    modelo = LogisticRegression(maxIter=30).fit(ensamblado.where(F.col("conjunto") == "entrenamiento"))
    return BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(
        modelo.transform(ensamblado.where(F.col("conjunto") == "validación")))


fuga = pd.DataFrame([
    {"variables": "base (monto, historial de la entidad, fin de año)", "auc": auc_rapido(NUMERICAS_RAPIDO)},
    {"variables": "base + dias_convocatoria (se conserva)", "auc": auc_rapido(NUMERICAS_RAPIDO + ["dias_convocatoria"])},
    {"variables": "base + n_adjudicaciones (fuga: se descarta)", "auc": auc_rapido(NUMERICAS_RAPIDO + ["n_adjudicaciones"])},
]).round(3)
print(fuga.to_string(index=False))
guardar_tabla(spark.createDataFrame(fuga), "oro_modelo_fuga",
              comentario="AUC en validacion de un modelo rapido con y sin columnas sospechosas de fuga")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Partición por fecha
# MAGIC
# MAGIC La pregunta es sobre llamados **futuros**, así que se separa por fecha (clase 10, sección 9): el modelo
# MAGIC aprende del pasado y se evalúa con años que no vio, como se usaría de verdad. Una partición al azar mezclaría
# MAGIC llamados de la misma entidad y del mismo mes en entrenamiento y prueba, y daría un resultado optimista
# MAGIC (se mide al final).
# MAGIC
# MAGIC | Conjunto | Años | Uso |
# MAGIC |---|---|---|
# MAGIC | Entrenamiento | 2012-2022 | Ajustar los modelos |
# MAGIC | Validación | 2023 | Comparar los dos modelos y la curva de aprendizaje |
# MAGIC | Desarrollo = entrenamiento + validación | 2012-2023 | Validación cruzada y modelos finales |
# MAGIC | **Prueba** | **2024-2025** | **Una sola vez, al final** |
# MAGIC | Nuevos | 2026 (año en curso) | Predicciones para usar |
# MAGIC
# MAGIC 2010 y 2011 solo alimentan el historial de las entidades. La prueba cae después de la Ley 7021/2022, que
# MAGIC cambió las modalidades: es la situación real del modelo y una prueba exigente.

# COMMAND ----------

con_resultado = datos.where(F.col("label").isNotNull())
entrenamiento = con_resultado.where(F.col("conjunto") == "entrenamiento")
validacion = con_resultado.where(F.col("conjunto") == "validación")
desarrollo = con_resultado.where(F.col("conjunto").isin("entrenamiento", "validación"))
prueba = con_resultado.where(F.col("conjunto") == "prueba")
nuevos = datos.where(F.col("conjunto") == "nuevos")

n = {nombre: df.count() for nombre, df in [("entrenamiento", entrenamiento), ("validación", validacion),
                                             ("desarrollo", desarrollo), ("prueba", prueba), ("nuevos", nuevos)]}
print(n)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Métricas y línea base
# MAGIC
# MAGIC | Métrica | Qué mide |
# MAGIC |---|---|
# MAGIC | **AUC** (principal) | Probabilidad de que un llamado con oferta única reciba un puntaje mayor que uno con competencia. 0,5 es el azar. No depende del umbral |
# MAGIC | F1, precisión y sensibilidad | Para la clase "una sola oferta", con el umbral 0,5: de los marcados, cuántos lo eran (precisión) y de los que lo eran, cuántos se marcaron (sensibilidad) |
# MAGIC | Exactitud | Proporción de aciertos. Con 40 % de positivos no alcanza sola: predecir siempre "más de una" ya acierta 60 % |
# MAGIC | AUC-PR | Área bajo la curva precisión-sensibilidad. Su azar es la proporción de positivos |
# MAGIC
# MAGIC La **línea base** es la clase más frecuente del desarrollo: "más de una oferta" para todos. Como referencia más
# MAGIC exigente se agrega una regla simple: marcar el llamado si la entidad tuvo más de 50 % de oferta única en años
# MAGIC anteriores.

# COMMAND ----------

EVAL_AUC = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")


def metricas(pred, puntaje="rawPrediction"):
    """Métricas de clasificación con los evaluadores de MLlib. `puntaje` puede ser un vector o un número."""
    binaria = lambda nombre: BinaryClassificationEvaluator(  # noqa: E731
        labelCol="label", rawPredictionCol=puntaje, metricName=nombre).evaluate(pred)
    multi = lambda nombre: MulticlassClassificationEvaluator(  # noqa: E731
        labelCol="label", predictionCol="prediction", metricName=nombre, metricLabel=1.0).evaluate(pred)
    return {"auc": binaria("areaUnderROC"), "auc_pr": binaria("areaUnderPR"), "f1": multi("fMeasureByLabel"),
            "precision": multi("precisionByLabel"), "sensibilidad": multi("recallByLabel"),
            "exactitud": multi("accuracy")}


def registrar(modelo, conjunto, met, segundos=None, params=None, filas_entrenamiento=None):
    """Guarda la fila de resultados y la registra en MLflow en el momento (clase 10, sección 10)."""
    fila = {"modelo": modelo, "conjunto": conjunto, **{k: round(v, 4) for k, v in met.items()},
            "segundos": None if segundos is None else round(segundos, 1),
            "hiperparametros": ", ".join(f"{k}={v}" for k, v in (params or {}).items()) or "—"}
    resultados.append(fila)
    print({k: fila[k] for k in ["modelo", "conjunto", "auc", "f1", "exactitud", "segundos"]})
    if mlflow is not None:
        try:
            with mlflow.start_run(run_name=f"{modelo} · {conjunto}"):
                mlflow.log_params({"modelo": modelo, "conjunto": conjunto, "semilla": SEMILLA,
                                   "filas_entrenamiento": filas_entrenamiento, **(params or {})})
                mlflow.log_metrics({k: v for k, v in met.items()} | ({"segundos": segundos} if segundos else {}))
        except Exception as error:
            print("MLflow:", type(error).__name__, str(error)[:200])


if mlflow is not None:
    try:
        usuario = spark.sql("SELECT current_user()").first()[0]
        mlflow.set_experiment(f"/Users/{usuario}/dncp_oferta_unica")
        print("Experimento MLflow:", f"/Users/{usuario}/dncp_oferta_unica")
    except Exception as error:
        print("No se pudo fijar el experimento de MLflow:", type(error).__name__, str(error)[:200])
        mlflow = None


def linea_base(df, tasa_desarrollo):
    """Clase más frecuente: 'más de una oferta' para todos; el puntaje constante da AUC 0,5."""
    return df.withColumn("puntaje", F.lit(float(tasa_desarrollo))).withColumn("prediction", F.lit(0.0))


def regla_entidad(df):
    return (df.withColumn("puntaje", F.col("ent_tasa_unica_previa"))
              .withColumn("prediction", (F.col("ent_tasa_unica_previa") > 0.5).cast("double")))


tasa_desarrollo = desarrollo.agg(F.avg("label")).first()[0]
print(f"Proporción de oferta única en el desarrollo: {tasa_desarrollo:.1%} -> clase más frecuente: más de una oferta")
registrar("línea base: clase más frecuente", "validación", metricas(linea_base(validacion, tasa_desarrollo), "puntaje"))
registrar("regla: historial de la entidad > 50 %", "validación", metricas(regla_entidad(validacion), "puntaje"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Dos modelos con las mismas etapas en un Pipeline
# MAGIC
# MAGIC `Imputer` (mediana, aprendida solo con el entrenamiento) → `StringIndexer` → `OneHotEncoder` →
# MAGIC `VectorAssembler` → modelo. La regresión logística agrega `StandardScaler`. `handleInvalid="keep"` manda a
# MAGIC "desconocida" una categoría que no estaba en el entrenamiento.

# COMMAND ----------

CATEGORICAS = ["modalidad_grupo", "tipo_entidad", "tipo_compra", "mes"]
NUMERICAS = ["log_monto", "dias_convocatoria", "sin_monto", "sin_plazo", "fin_de_anio", "financiamiento_externo",
             "ent_llamados_previos_log", "ent_tasa_unica_previa", "tasa_global_previa"]
IMPUTAR = ["log_monto", "dias_convocatoria"]


def etapas_comunes():
    numericas = [f"{c}_imp" if c in IMPUTAR else c for c in NUMERICAS]
    return [
        Imputer(inputCols=IMPUTAR, outputCols=[f"{c}_imp" for c in IMPUTAR], strategy="median"),
        StringIndexer(inputCols=CATEGORICAS, outputCols=[f"{c}_idx" for c in CATEGORICAS], handleInvalid="keep"),
        OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAS], outputCols=[f"{c}_vec" for c in CATEGORICAS]),
        VectorAssembler(inputCols=numericas + [f"{c}_vec" for c in CATEGORICAS], outputCol="features",
                        handleInvalid="keep"),
    ]


def pipeline_lr(regParam=0.01, elasticNetParam=0.0):
    return Pipeline(stages=etapas_comunes() + [
        StandardScaler(inputCol="features", outputCol="features_esc"),
        LogisticRegression(featuresCol="features_esc", labelCol="label", maxIter=50,
                           regParam=regParam, elasticNetParam=elasticNetParam)])


def pipeline_rf(numTrees=50, maxDepth=8):
    return Pipeline(stages=etapas_comunes() + [
        RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=numTrees, maxDepth=maxDepth,
                               seed=SEMILLA)])


def entrenar(pipeline, df):
    inicio = time.time()
    modelo = pipeline.fit(df)
    return modelo, time.time() - inicio


modelo_lr, seg_lr = entrenar(pipeline_lr(), entrenamiento)
registrar("regresión logística", "validación", metricas(modelo_lr.transform(validacion)), seg_lr,
          {"regParam": 0.01}, n["entrenamiento"])
modelo_rf, seg_rf = entrenar(pipeline_rf(), entrenamiento)
registrar("bosque aleatorio", "validación", metricas(modelo_rf.transform(validacion)), seg_rf,
          {"numTrees": 50, "maxDepth": 8}, n["entrenamiento"])

en_validacion = {r["modelo"]: r["auc"] for r in resultados if r["conjunto"] == "validación"}
MEJOR = "bosque aleatorio" if en_validacion["bosque aleatorio"] >= en_validacion["regresión logística"] else "regresión logística"
print("Mejor en validación:", MEJOR)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. ¿Hacen falta todos los datos? Curva de aprendizaje
# MAGIC
# MAGIC El mismo bosque con el 10, 25, 50 y 100 % del entrenamiento, medido siempre con la validación (la prueba no se
# MAGIC toca). Si la curva se aplana, una muestra alcanza; si sigue subiendo, más datos ayudan.

# COMMAND ----------

curva = []
for fraccion in [0.1, 0.25, 0.5, 1.0]:
    muestra = entrenamiento if fraccion == 1.0 else entrenamiento.sample(fraction=fraccion, seed=SEMILLA)
    modelo_, segundos_ = entrenar(pipeline_rf(numTrees=30), muestra)
    curva.append({"fraccion": fraccion, "filas": muestra.count(),
                  "auc_validacion": round(EVAL_AUC.evaluate(modelo_.transform(validacion)), 4),
                  "segundos": round(segundos_, 1)})
    print(curva[-1])
guardar_tabla(spark.createDataFrame(pd.DataFrame(curva)), "oro_modelo_curva",
              comentario="Curva de aprendizaje del bosque: AUC en validacion segun filas de entrenamiento")

tabla_curva = pd.DataFrame(curva)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(tabla_curva["filas"], tabla_curva["auc_validacion"], marker="o", color="#1d5fb4")
ax.set_xlabel("Llamados de entrenamiento")
ax.set_ylabel("AUC en validación (2023)")
ax.set_title("Curva de aprendizaje del bosque aleatorio")
ax.grid(alpha=0.3)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Validación cruzada sobre el mejor modelo
# MAGIC
# MAGIC `CrossValidator` con 3 particiones del desarrollo (2012-2023) y una grilla de 4 combinaciones: 12 modelos más
# MAGIC uno final entrenado con todo el desarrollo. Los hiperparámetros se eligen por el AUC promedio de validación,
# MAGIC nunca con la prueba.

# COMMAND ----------

if MEJOR == "bosque aleatorio":
    estimador = RandomForestClassifier(featuresCol="features", labelCol="label", seed=SEMILLA)
    pipeline_cv = Pipeline(stages=etapas_comunes() + [estimador])
    grilla = (ParamGridBuilder().addGrid(estimador.maxDepth, [6, 10])
              .addGrid(estimador.numTrees, [30, 60]).build())
else:
    estimador = LogisticRegression(featuresCol="features_esc", labelCol="label", maxIter=50)
    pipeline_cv = Pipeline(stages=etapas_comunes() + [StandardScaler(inputCol="features", outputCol="features_esc"),
                                                      estimador])
    grilla = (ParamGridBuilder().addGrid(estimador.regParam, [0.001, 0.01, 0.1])
              .addGrid(estimador.elasticNetParam, [0.0, 0.5]).build())

validacion_cruzada = CrossValidator(estimator=pipeline_cv, estimatorParamMaps=grilla, evaluator=EVAL_AUC,
                                    numFolds=3, parallelism=2, seed=SEMILLA)
inicio = time.time()
modelo_cv = validacion_cruzada.fit(desarrollo)
seg_cv = time.time() - inicio
print(f"{len(grilla) * 3 + 1} modelos entrenados en {seg_cv:.0f} s")

filas_cv = [{**{p.name: v for p, v in combinacion.items()}, "auc_promedio": round(auc, 4)}
            for combinacion, auc in zip(grilla, modelo_cv.avgMetrics)]
tabla_cv = pd.DataFrame(filas_cv)
print(tabla_cv.to_string(index=False))
guardar_tabla(spark.createDataFrame(tabla_cv.astype({c: "float64" for c in tabla_cv.columns})), "oro_modelo_cv",
              comentario="Grilla de la validacion cruzada: AUC promedio de 3 particiones por combinacion")

final = modelo_cv.bestModel
ultimo = final.stages[-1]
params_cv = ({"numTrees": ultimo.getNumTrees, "maxDepth": ultimo.getMaxDepth()} if MEJOR == "bosque aleatorio"
             else {"regParam": ultimo.getRegParam(), "elasticNetParam": ultimo.getElasticNetParam()})
print("Elegido:", params_cv)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Umbral de decisión
# MAGIC
# MAGIC Con el umbral 0,5 el modelo marca pocos llamados: acierta mucho cuando marca, pero deja pasar la mayoría de los
# MAGIC casos. El umbral se elige con la **validación 2023**, con el modelo de la sección 5 (entrenado con 2012-2022): el
# MAGIC que da el mayor F1 para la clase "una sola oferta". La prueba sigue sin tocarse.

# COMMAND ----------

modelo_sel = modelo_rf if MEJOR == "bosque aleatorio" else modelo_lr
prob_val = modelo_sel.transform(validacion).select("label", vector_to_array("probability")[1].alias("p"))
UMBRALES = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
conteos = prob_val.agg(
    F.sum("label").alias("positivos"),
    *[F.sum(((F.col("p") >= u) & (F.col("label") == 1)).cast("int")).alias(f"vp_{i}") for i, u in enumerate(UMBRALES)],
    *[F.sum(((F.col("p") >= u) & (F.col("label") == 0)).cast("int")).alias(f"fp_{i}") for i, u in enumerate(UMBRALES)],
).first()
filas_umbral = []
for i, u in enumerate(UMBRALES):
    vp, fp, pos = conteos[f"vp_{i}"] or 0, conteos[f"fp_{i}"] or 0, conteos["positivos"] or 0
    filas_umbral.append({"umbral": u, "marcados": int(vp + fp),
                         "precision": round(vp / (vp + fp), 4) if vp + fp else 0.0,
                         "sensibilidad": round(vp / pos, 4) if pos else 0.0,
                         "f1": round(2 * vp / (2 * vp + fp + (pos - vp)), 4) if pos else 0.0})
tabla_umbral = pd.DataFrame(filas_umbral)
UMBRAL = float(tabla_umbral.loc[tabla_umbral.f1.idxmax(), "umbral"])
print(tabla_umbral.to_string(index=False))
print("Umbral elegido en validación:", UMBRAL)
guardar_tabla(spark.createDataFrame(tabla_umbral), "oro_modelo_umbral",
              comentario="F1, precision y sensibilidad en validacion 2023 segun el umbral de probabilidad")


def con_umbral(pred, umbral):
    """Reemplaza la predicción por 'probabilidad >= umbral'."""
    return pred.withColumn("prediction", (vector_to_array("probability")[1] >= umbral).cast("double"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Evaluación final con la prueba (2024-2025)
# MAGIC
# MAGIC Los dos modelos se vuelven a entrenar con todo el desarrollo, con los mismos hiperparámetros de la sección 5,
# MAGIC para compararlos en igualdad con el modelo de la validación cruzada. La prueba se usa **una sola vez**, acá.

# COMMAND ----------

lr_final, seg_lr_f = entrenar(pipeline_lr(), desarrollo)
rf_final, seg_rf_f = entrenar(pipeline_rf(), desarrollo)

registrar("línea base: clase más frecuente", "prueba", metricas(linea_base(prueba, tasa_desarrollo), "puntaje"))
registrar("regla: historial de la entidad > 50 %", "prueba", metricas(regla_entidad(prueba), "puntaje"))
registrar("regresión logística", "prueba", metricas(lr_final.transform(prueba)), seg_lr_f, {"regParam": 0.01},
          n["desarrollo"])
registrar("bosque aleatorio", "prueba", metricas(rf_final.transform(prueba)), seg_rf_f,
          {"numTrees": 50, "maxDepth": 8}, n["desarrollo"])
registrar(f"{MEJOR} con validación cruzada", "prueba", metricas(final.transform(prueba)), seg_cv, params_cv,
          n["desarrollo"])
registrar(f"{MEJOR} con validación cruzada, umbral {UMBRAL}", "prueba",
          metricas(con_umbral(final.transform(prueba), UMBRAL)), seg_cv, {**params_cv, "umbral": UMBRAL}, n["desarrollo"])

def guardar_resultados():
    tabla_resultados = pd.DataFrame(resultados)
    guardar_tabla(spark.createDataFrame(tabla_resultados.astype({"segundos": "float64"}))
                  .withColumn("segundos", F.when(~F.isnan("segundos"), F.col("segundos"))), "oro_modelo_resultados",
                  comentario="Metricas de la linea base y de los modelos en validacion, prueba y particion al azar")


guardar_resultados()
mostrar(leer("oro_modelo_resultados").where("conjunto = 'prueba'"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Matriz de confusión del modelo final (con el umbral elegido en validación)

# COMMAND ----------

pred_prueba = (con_umbral(final.transform(prueba), UMBRAL)
               .withColumn("prob_oferta_unica", vector_to_array("probability")[1]))
confusion = (pred_prueba.groupBy("label", "prediction").count()
             .withColumn("real", F.when(F.col("label") == 1, "una sola oferta").otherwise("más de una"))
             .withColumn("predicho", F.when(F.col("prediction") == 1, "una sola oferta").otherwise("más de una"))
             .groupBy("real").pivot("predicho", ["una sola oferta", "más de una"]).sum("count")
             .orderBy(F.desc("real")))
mostrar(confusion)

# COMMAND ----------

# MAGIC %md
# MAGIC ### ¿Cuánto optimismo tendría una partición al azar?
# MAGIC
# MAGIC Solo como referencia (no se usa para elegir nada): el mismo bosque entrenado con el 80 % al azar de 2012-2025
# MAGIC y medido con el 20 % restante.

# COMMAND ----------

todos = con_resultado.where(F.col("anio").between(2012, 2025))
azar_entrena, azar_prueba = todos.randomSplit([0.8, 0.2], seed=SEMILLA)
rf_azar, seg_azar = entrenar(pipeline_rf(), azar_entrena)
registrar("bosque aleatorio, partición al azar (referencia)", "20 % al azar", metricas(rf_azar.transform(azar_prueba)),
          seg_azar, {"numTrees": 50, "maxDepth": 8})
guardar_resultados()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. ¿Dónde se equivoca el modelo?
# MAGIC
# MAGIC Un AUC promedio esconde grupos con peor desempeño. Se calcula el error en **todas** las filas de la prueba,
# MAGIC por tipo de entidad, modalidad, año y tamaño del llamado. `prob_media` frente a `pct_real` muestra si el modelo
# MAGIC subestima o sobreestima la oferta única en cada grupo.

# COMMAND ----------

TRAMO_MONTO = (F.when(F.col("monto_estimado_pyg").isNull(), "5. sin monto")
               .when(F.col("monto_estimado_pyg") < 5e7, "1. menos de 50 millones")
               .when(F.col("monto_estimado_pyg") < 5e8, "2. 50 a 500 millones")
               .when(F.col("monto_estimado_pyg") < 5e9, "3. 500 a 5.000 millones")
               .otherwise("4. 5.000 millones o más"))
con_error = (pred_prueba.withColumn("tramo_monto", TRAMO_MONTO)
             .withColumn("anio_txt", F.col("anio").cast("string"))
             .withColumn("acierto", (F.col("prediction") == F.col("label")).cast("double")))


def errores_por(columna, nombre):
    return (con_error.groupBy(F.col(columna).alias("grupo"))
            .agg(F.count("*").alias("llamados"),
                 F.round(F.avg("label") * 100, 1).alias("pct_real"),
                 F.round(F.avg("prob_oferta_unica") * 100, 1).alias("prob_media"),
                 F.round(F.avg("acierto") * 100, 1).alias("exactitud"),
                 F.round(F.try_divide(F.sum(F.col("label") * F.col("prediction")), F.sum("label")) * 100, 1)
                  .alias("sensibilidad"))
            .withColumn("dimension", F.lit(nombre))
            .withColumn("brecha", F.round(F.col("prob_media") - F.col("pct_real"), 1)))


errores = (errores_por("tipo_entidad", "tipo de entidad")
           .unionByName(errores_por("modalidad_grupo", "modalidad"))
           .unionByName(errores_por("anio_txt", "año"))
           .unionByName(errores_por("tramo_monto", "monto estimado")))
guardar_tabla(errores.select("dimension", "grupo", "llamados", "pct_real", "prob_media", "brecha", "exactitud",
                             "sensibilidad"),
              "oro_modelo_errores", comentario="Error del modelo final en la prueba por grupo")
mostrar(leer("oro_modelo_errores").where("llamados >= 100").orderBy("dimension", F.desc("llamados")), 40)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Calibración: ¿la probabilidad dice la verdad?
# MAGIC
# MAGIC Se ordenan los llamados de la prueba por probabilidad y se parten en 10 grupos iguales. En cada decil se
# MAGIC compara la probabilidad media con la proporción real de oferta única.

# COMMAND ----------

calibracion = (pred_prueba
               .withColumn("decil", F.ntile(10).over(Window.orderBy("prob_oferta_unica")))
               .groupBy("decil")
               .agg(F.count("*").alias("llamados"),
                    F.round(F.avg("prob_oferta_unica") * 100, 1).alias("prob_media"),
                    F.round(F.avg("label") * 100, 1).alias("pct_real"))
               .orderBy("decil"))
guardar_tabla(calibracion, "oro_modelo_calibracion", comentario="Probabilidad media y tasa real por decil en la prueba")
tabla_cal = leer("oro_modelo_calibracion").orderBy("decil").toPandas()

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(tabla_cal["decil"], tabla_cal["pct_real"], marker="o", color="#a4471a", label="% real de oferta única")
ax.plot(tabla_cal["decil"], tabla_cal["prob_media"], marker="s", color="#1d5fb4", label="probabilidad media")
ax.set_xlabel("Decil de probabilidad (1 = menor riesgo)")
ax.set_ylabel("%")
ax.set_title("Prueba 2024-2025: probabilidad predicha y resultado real")
ax.grid(alpha=0.3)
ax.legend()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### ¿Qué aprendió el modelo?

# COMMAND ----------

try:
    atributos = final.transform(prueba.limit(1)).schema["features"].metadata["ml_attr"]["attrs"]
    nombres = {a["idx"]: a["name"] for grupo in atributos.values() for a in grupo}
except Exception:
    nombres = {}


def variable_original(nombre):
    for c in CATEGORICAS + IMPUTAR:
        if nombre.startswith(c):
            return c
    return nombre


if MEJOR == "bosque aleatorio":
    # Importancia de los árboles, sumada por variable original
    pesos = ultimo.featureImportances.toArray()
    tabla_imp = pd.DataFrame({"variable": [nombres.get(i, f"posición {i}") for i in range(len(pesos))],
                              "importancia": [float(p) for p in pesos]})
    tabla_imp["variable_original"] = tabla_imp["variable"].map(variable_original)
    importancias = tabla_imp.groupby("variable_original", as_index=False)["importancia"].sum()
else:
    # En la regresión logística, cuánto mueve cada variable el puntaje: desvío estándar de su aporte
    # (coeficiente x valor estandarizado) en una muestra de la prueba. Sumar |coeficientes| favorecería
    # a las variables con muchas categorías.
    coef = np.array(ultimo.coefficients.toArray())
    muestra = (final.transform(prueba.sample(fraction=min(1.0, 5000 / n["prueba"]), seed=SEMILLA))
               .select(vector_to_array("features_esc").alias("x")).toPandas())
    aportes = np.array(muestra["x"].tolist()) * coef
    grupo_de = pd.Series([variable_original(nombres.get(i, f"posición {i}")) for i in range(len(coef))])
    importancias = pd.DataFrame([{"variable_original": g, "importancia": float(aportes[:, idx.values].sum(axis=1).std())}
                                 for g, idx in grupo_de.groupby(grupo_de).groups.items()])
    coeficientes = (pd.DataFrame({"variable": [nombres.get(i, f"posición {i}") for i in range(len(coef))],
                                  "coeficiente": coef.round(4)})
                    .assign(abs=lambda d: d.coeficiente.abs()).sort_values("abs", ascending=False)
                    .drop(columns="abs").head(15))
    guardar_tabla(spark.createDataFrame(coeficientes), "oro_modelo_coeficientes",
                  comentario="Los 15 coeficientes estandarizados de mayor magnitud de la regresion logistica")
    print(coeficientes.to_string(index=False))
importancias = importancias.sort_values("importancia", ascending=False)
importancias["importancia"] = (importancias["importancia"] / importancias["importancia"].sum()).round(4)
guardar_tabla(spark.createDataFrame(importancias.rename(columns={"variable_original": "variable"})),
              "oro_modelo_importancias", comentario="Importancia relativa de cada variable original en el modelo final")
print(importancias.to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Deriva entre el entrenamiento y la prueba
# MAGIC
# MAGIC PSI de las variables principales entre el desarrollo y la prueba (menos de 0,1 estable; de 0,1 a 0,25
# MAGIC moderado; más de 0,25 importante), como en la sección 9 de la clase 10.

# COMMAND ----------

def proporciones(df, columna, cortes):
    tramos = Bucketizer(splits=cortes, inputCol=columna, outputCol="tramo", handleInvalid="keep")
    conteo = {f["tramo"]: f["count"] for f in tramos.transform(df.fillna(-1.0, subset=[columna]))
              .groupBy("tramo").count().collect()}
    total = sum(conteo.values())
    return {t: c / total for t, c in conteo.items()}


def psi(columna, cortes):
    antes, despues = proporciones(desarrollo, columna, cortes), proporciones(prueba, columna, cortes)
    return sum((max(despues.get(t, 0), 1e-4) - max(antes.get(t, 0), 1e-4))
               * math.log(max(despues.get(t, 0), 1e-4) / max(antes.get(t, 0), 1e-4)) for t in set(antes) | set(despues))


INF = float("inf")
deriva = pd.DataFrame([
    {"variable": "log_monto", "psi": psi("log_monto", [-INF, 0, 15, 17, 19, 21, 23, INF])},
    {"variable": "dias_convocatoria", "psi": psi("dias_convocatoria", [-INF, 0, 7, 14, 21, 30, 60, INF])},
    {"variable": "ent_tasa_unica_previa", "psi": psi("ent_tasa_unica_previa", [-INF, 0.2, 0.3, 0.4, 0.5, 0.6, INF])},
    {"variable": "label (oferta única)", "psi": psi("label", [-INF, 0.5, INF])},
]).round(3)
print(deriva.to_string(index=False))
guardar_tabla(spark.createDataFrame(deriva), "oro_modelo_deriva",
              comentario="PSI de las variables principales entre el desarrollo (2012-2023) y la prueba (2024-2025)")
nuevas = prueba.select("categoria").distinct().join(desarrollo.select("categoria").distinct(), "categoria", "left_anti")
con_nueva = prueba.join(nuevas, "categoria", "left_semi").count()
print(f"Categorías detalladas de la prueba que no aparecen en el desarrollo: {nuevas.count()} "
      f"({con_nueva / n['prueba']:.0%} de los llamados de prueba). Por eso el modelo usa tipo_compra.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Guardar el modelo, volver a cargarlo y escribir las predicciones
# MAGIC
# MAGIC El pipeline elegido se guarda en el volumen `modelos`, se vuelve a cargar y se usa para escribir la tabla oro
# MAGIC `oro_predicciones_oferta_unica`: los llamados de la prueba (con su resultado real) y los de 2026, incluidos
# MAGIC los que todavía no tienen ofertas. La tabla no contiene datos de personas: solo el llamado y la entidad pública.

# COMMAND ----------

ruta_modelo = f"{RUTA_MODELOS}/oferta_unica_{'bosque' if MEJOR == 'bosque aleatorio' else 'logistica'}"
try:
    final.write().overwrite().save(ruta_modelo)
    cargado = PipelineModel.load(ruta_modelo)
    print("Modelo guardado y vuelto a cargar desde", ruta_modelo)
except Exception as error:
    print("No se pudo guardar el modelo:", type(error).__name__, str(error)[:200])
    cargado = final

predicciones = (con_umbral(cargado.transform(datos.where(F.col("conjunto").isin("prueba", "nuevos"))), UMBRAL)
    .withColumn("prob_oferta_unica", F.round(vector_to_array("probability")[1], 4))
    .select("ocid", "anio", "conjunto", "entidad", "tipo_entidad", "modalidad", "modalidad_grupo", "categoria",
            "monto_estimado_pyg", "dias_convocatoria", "prob_oferta_unica",
            F.col("prediction").cast("int").alias("prediccion"),
            F.col("label").cast("int").alias("oferta_unica_real"),
            F.when(F.col("prob_oferta_unica") >= 0.6, "alta").when(F.col("prob_oferta_unica") >= 0.4, "media")
             .otherwise("baja").alias("nivel_alerta")))
guardar_tabla(predicciones, "oro_predicciones_oferta_unica",
              comentario="Probabilidad de oferta unica por llamado (prueba 2024-2025 y llamados de 2026)")
mostrar(leer("oro_predicciones_oferta_unica").groupBy("conjunto", "nivel_alerta")
        .agg(F.count("*").alias("llamados"), F.round(F.avg("oferta_unica_real") * 100, 1).alias("pct_real"))
        .orderBy("conjunto", "nivel_alerta"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Gobernanza (clase 11)
# MAGIC Cada tabla tiene su comentario (lo pone `guardar_tabla`). Además se etiquetan con su capa y con si contienen
# MAGIC datos personales, para que quien las use sepa qué puede publicar.

# COMMAND ----------

ETIQUETAS = {"oro_modelo_dataset": "no", "oro_modelo_resultados": "no", "oro_modelo_errores": "no",
             "oro_modelo_fuga": "no", "oro_modelo_deriva": "no", "oro_modelo_coeficientes": "no",
             "oro_modelo_umbral": "no",
             "oro_modelo_calibracion": "no", "oro_modelo_importancias": "no", "oro_modelo_curva": "no",
             "oro_modelo_cv": "no", "oro_predicciones_oferta_unica": "no"}
ETIQUETAS.update({"plata_adjudicaciones": "si", "plata_contratos": "si"})   # nombre y RUC de personas físicas
if EN_DATABRICKS:
    for nombre, personales in ETIQUETAS.items():
        if not tabla_existe(nombre):
            continue
        capa = "plata" if nombre.startswith("plata") else "oro"
        try:
            spark.sql(f"ALTER TABLE {tabla(nombre)} SET TAGS ('capa' = '{capa}', 'datos_personales' = '{personales}')")
        except Exception as error:
            print(f"No se pudo etiquetar {nombre}:", type(error).__name__, str(error)[:150])
    print("Etiquetas aplicadas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Datos y ética (clase 11)
# MAGIC
# MAGIC **Datos personales.** Los datos son públicos por ley, pero no todos son anónimos. Entre los proveedores hay
# MAGIC personas físicas cuyo RUC deriva de la cédula y cuyo nombre aparece en `plata_adjudicaciones` y
# MAGIC `plata_contratos` (etiquetadas `datos_personales = si`). Los contactos de las entidades (nombres, correos,
# MAGIC teléfonos) existen en el OCDS pero **no se cargan**: el esquema de bronce los deja afuera (minimización). El modelo no
# MAGIC usa ningún dato de proveedores y la tabla de predicciones solo identifica llamados y entidades públicas.
# MAGIC
# MAGIC **Variables sustitutas.** `tipo_entidad` y el historial de la entidad pueden funcionar como sustitutos de la
# MAGIC región o del tamaño del municipio: una municipalidad chica del interior tiene menos proveedores cerca y
# MAGIC recibe menos ofertas por razones de mercado, no por irregularidad.
# MAGIC
# MAGIC **A quién podría perjudicar.** Si una probabilidad alta se leyera como sospecha, las entidades con mercados
# MAGIC chicos quedarían marcadas una y otra vez, y el propio historial (que entra como variable) reforzaría la marca.
# MAGIC La sección 9 muestra por grupo dónde el modelo subestima o sobreestima.
# MAGIC
# MAGIC **Uso responsable.** La predicción sirve para **ayudar a competir** (difundir, revisar el pliego, extender
# MAGIC el plazo) antes de que cierre la convocatoria, no para sancionar. Toda decisión la toma una persona que puede
# MAGIC revisarla. La Ley 7593/2025 reconoce el derecho a pedir la revisión de decisiones automatizadas (art. 33).

# COMMAND ----------

mostrar(leer("oro_modelo_resultados").orderBy("conjunto", F.desc("auc")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Anexo: resumen de resultados en una línea
# MAGIC Todas las cifras que usa el informe, en JSON, para copiarlas sin descargar cada tabla.

# COMMAND ----------

import json

RESUMEN = {nombre: leer(nombre).toPandas().to_dict(orient="records") for nombre in
           ["oro_modelo_resultados", "oro_modelo_cv", "oro_modelo_curva", "oro_modelo_calibracion", "oro_modelo_fuga",
            "oro_modelo_deriva", "oro_modelo_importancias", "oro_modelo_umbral"]}
RESUMEN["errores"] = leer("oro_modelo_errores").where("llamados >= 100").toPandas().to_dict(orient="records")
RESUMEN["alertas"] = (leer("oro_predicciones_oferta_unica").groupBy("conjunto", "nivel_alerta", "prediccion",
                                                                   "oferta_unica_real").count()
                      .toPandas().to_dict(orient="records"))
print(json.dumps(RESUMEN, ensure_ascii=False, default=str))
