# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · El pipeline como trabajo programado (clase 11)
# MAGIC
# MAGIC Hasta aquí los notebooks se ejecutaron a mano. Este notebook crea un **trabajo** (*job*) de Databricks que los
# MAGIC ejecuta en orden, como un DAG:
# MAGIC
# MAGIC `bronce (01) → plata (02) → { oro y rendimiento (03), modelo (04) }`
# MAGIC
# MAGIC 03 y 04 dependen de plata y no entre sí, así que corren en paralelo. `plata` tiene un reintento para fallas
# MAGIC pasajeras. La programación (lunes a las 6:00 de Asunción) queda **en pausa** para no gastar la cuota diaria de
# MAGIC Free Edition; se puede lanzar a mano con *Run now*.
# MAGIC
# MAGIC Todas las tareas son **idempotentes**: 01 no vuelve a cargar archivos ya cargados y 02 a 04 reescriben sus
# MAGIC tablas, así que un reintento o una ejecución repetida no duplica datos.
# MAGIC
# MAGIC **Límite conocido:** el archivo del año en curso (`2026.jsonl.gz`) se actualiza en la fuente con el mismo nombre.
# MAGIC Como 01 identifica los archivos por nombre, para incorporar la versión nueva hay que borrar ese año de bronce
# MAGIC (`DELETE FROM ... WHERE anio_archivo = 2026`) y volver a subir el archivo. Automatizarlo con `replaceWhere` o
# MAGIC con Auto Loader (clase 9) es el siguiente paso.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()   # dentro de un notebook se autentica solo
ruta_actual = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()  # noqa: F821
CARPETA = ruta_actual.rsplit("/", 1)[0]   # la carpeta donde están 01 a 05
NOMBRE_TRABAJO = "dncp_pipeline_proyecto"
print("Notebooks en:", CARPETA)

# COMMAND ----------

def tarea(clave, notebook, depende_de=(), reintentos=0):
    return jobs.Task(
        task_key=clave,
        notebook_task=jobs.NotebookTask(notebook_path=f"{CARPETA}/{notebook}"),
        depends_on=[jobs.TaskDependency(task_key=d) for d in depende_de],
        max_retries=reintentos,
        min_retry_interval_millis=60_000,
        timeout_seconds=3600,
    )


for anterior in w.jobs.list(name=NOMBRE_TRABAJO):   # volver a ejecutar la celda reemplaza el trabajo
    w.jobs.delete(anterior.job_id)

trabajo = w.jobs.create(
    name=NOMBRE_TRABAJO,
    tasks=[
        tarea("bronce", "01_bronce"),
        tarea("plata", "02_plata", ["bronce"], reintentos=1),
        tarea("oro_y_rendimiento", "03_oro_y_rendimiento", ["plata"]),
        tarea("modelo", "04_modelo_mllib", ["plata"]),
    ],
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 6 ? * MON",
                               timezone_id="America/Asuncion",
                               pause_status=jobs.PauseStatus.PAUSED),
    max_concurrent_runs=1,
    tags={"proyecto": "dncp", "curso": "datos-masivos"},
)
JOB_ID = trabajo.job_id
print("Trabajo creado:", f"{w.config.host}/jobs/{JOB_ID}")

# COMMAND ----------

# MAGIC %md
# MAGIC Abrir el enlace: la pestaña **Tasks** dibuja el DAG. Para ejecutarlo: **Run now** (tarda unos minutos más que
# MAGIC a mano porque cada tarea arranca su propio cómputo serverless). En **Runs** se ve el estado de cada tarea y,
# MAGIC si una falla, **Repair run** vuelve a correr solo lo que falló.
# MAGIC
# MAGIC **Linaje (clase 11):** *Catalog* › `workspace` › `dncp` › `oro_predicciones_oferta_unica` › **Lineage** muestra la
# MAGIC cadena `bronce_ocds → plata_procesos → oro_modelo_dataset → oro_predicciones_oferta_unica` y los notebooks que
# MAGIC la produjeron.

# COMMAND ----------

programacion = w.jobs.get(JOB_ID).settings.schedule
print("Programación:", programacion.quartz_cron_expression, "·", programacion.timezone_id, "·",
      programacion.pause_status.value)

# Para borrar el trabajo al terminar la evaluación, quitar el comentario:
# w.jobs.delete(JOB_ID)
