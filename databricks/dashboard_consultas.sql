-- Consultas del dashboard del Avance 1 (una por dataset).
-- Si la importación de dashboard_dncp.lvdash.json falla: New > Dashboard > pestaña Data >
-- Create from SQL, pegar cada consulta y agregar el gráfico indicado en el comentario.

-- Dataset: kpi
--   counter: Llamados publicados
--   counter: % de llamados con una sola oferta
--   counter: Monto adjudicado (billones de PYG)
SELECT (SELECT SUM(llamados) FROM workspace.dncp.oro_p1_anio)                                         AS llamados,
       (SELECT ROUND(SUM(monto_billones_pyg), 1) FROM workspace.dncp.oro_p1_anio)                     AS monto_billones,
       (SELECT ROUND(100 * SUM(una_sola_oferta) / SUM(llamados_con_oferta), 1) FROM workspace.dncp.oro_p2_anio) AS pct_una_oferta;

-- Dataset: p1_anio
--   bar: Llamados publicados por año
--   bar: Monto adjudicado por año (billones de PYG)
SELECT anio, llamados, solo_planificacion, adjudicaciones, contratos, monto_billones_pyg
FROM workspace.dncp.oro_p1_anio
WHERE anio BETWEEN '2011' AND '2025'
ORDER BY anio;

-- Dataset: p2_tipo
--   bar: % con una sola oferta por tipo de entidad
SELECT tipo_entidad, pct_una_oferta, llamados_con_oferta FROM workspace.dncp.oro_p2_tipo_entidad ORDER BY pct_una_oferta DESC;

-- Dataset: p2_modalidad
--   bar: % con una sola oferta por modalidad (1.000 llamados o más)
SELECT modalidad, pct_una_oferta, llamados_con_oferta FROM workspace.dncp.oro_p2_modalidad
WHERE llamados_con_oferta >= 1000 ORDER BY pct_una_oferta DESC;

-- Dataset: p3_resumen
--   counter: Desvío mediano (%)
--   counter: % adjudicados por encima del estimado
--   counter: % más de 10% por encima del estimado
SELECT procesos, mediana, pct_sobre_estimado, pct_sobre_10, pct_bajo_10 FROM workspace.dncp.oro_p3_resumen;

-- Dataset: p3_categoria
--   bar: Categorías con más procesos adjudicados más de 10% sobre el estimado
SELECT categoria, pct_sobre_10, mediana, procesos FROM workspace.dncp.oro_p3_categoria
ORDER BY pct_sobre_10 DESC LIMIT 10;

-- Dataset: p4_top
--   table: Los 20 proveedores con mayor monto contratado
SELECT proveedor, ruc, contratos, entidades, monto_miles_millones_pyg
FROM workspace.dncp.oro_p4_top_proveedores ORDER BY monto_miles_millones_pyg DESC LIMIT 20;

-- Dataset: p4_ruc
--   table: Contratos del RUC consultado (widget del notebook 03)
SELECT CAST(fecha_firma AS STRING) AS fecha_firma, entidad, modalidad, monto, moneda, contrato_id
FROM workspace.dncp.oro_p4_contratos_ruc ORDER BY monto DESC;

-- Dataset: p5_niveles
--   bar: Entidades por nivel de concentración (HHI)
SELECT nivel_hhi, entidades, cuota_top10_mediana FROM workspace.dncp.oro_p5_niveles_hhi ORDER BY nivel_hhi;

-- Dataset: p5_entidades
--   table: Concentración en las 15 entidades con mayor monto adjudicado
SELECT entidad, tipo_entidad, adjudicaciones, proveedores, cuota_top1, cuota_top10, hhi
FROM workspace.dncp.oro_p5_entidades WHERE adjudicaciones >= 20
ORDER BY monto_miles_millones_pyg DESC LIMIT 15;

-- Dataset: p6_modalidad
--   bar: Días de convocatoria (mediana) por modalidad
SELECT modalidad, mediana, procesos FROM workspace.dncp.oro_p6_dias_modalidad ORDER BY procesos DESC LIMIT 8;

-- Dataset: p6_tramos
--   bar: % de llamados con una sola oferta según los días de convocatoria
SELECT tramo_dias, pct_una_oferta, oferentes_promedio, llamados FROM workspace.dncp.oro_p6_tramos ORDER BY tramo_dias;

-- Dataset: p7_resumen
--   bar: Monto adjudicado por grupo (billones de PYG)
SELECT grupo, metodo, monto_billones_pyg, items FROM workspace.dncp.oro_p7_resumen;

-- Dataset: p7_entidades
--   table: Entidades que concentran el gasto de cada grupo (catálogo)
SELECT grupo, puesto, entidad, monto_billones_pyg, cuota_pct FROM workspace.dncp.oro_p7_top_entidades ORDER BY grupo, puesto;

-- Dataset: rend_opt
--   table: Optimizaciones: tiempo antes y después de cambiar una sola cosa
SELECT optimizacion, tiempo_antes_s, tiempo_despues_s, mejora_pct, plan_antes, plan_despues
FROM workspace.dncp.oro_rendimiento_optimizaciones ORDER BY optimizacion;

-- Dataset: rend_consultas
--   table: Tiempo de cada consulta (dos ejecuciones) y resumen del plan físico
SELECT consulta, tiempo_1_s, tiempo_2_s, filas_resultado, resumen_plan
FROM workspace.dncp.oro_rendimiento_consultas WHERE etapa = 'consulta';

-- Dataset: mod_kpi
--   counter: AUC del modelo final en la prueba
--   counter: F1 de la clase 'una sola oferta'
--   counter: % de llamados con oferta única que el modelo detecta
SELECT ROUND(MAX(CASE WHEN modelo LIKE '%umbral%' THEN auc END), 3)          AS auc_modelo,
       ROUND(MAX(CASE WHEN modelo LIKE '%umbral%' THEN f1 END), 3)           AS f1_modelo,
       ROUND(100 * MAX(CASE WHEN modelo LIKE '%umbral%' THEN sensibilidad END), 1) AS sensibilidad_pct,
       ROUND(100 * MAX(CASE WHEN modelo LIKE 'línea base%' THEN exactitud END), 1)       AS exactitud_base_pct
FROM workspace.dncp.oro_modelo_resultados WHERE conjunto = 'prueba';

-- Dataset: mod_resultados
--   table: Línea base y modelos: métricas en la prueba 2024-2025
SELECT modelo, conjunto, hiperparametros, auc, auc_pr, f1, precision, sensibilidad, exactitud, segundos
FROM workspace.dncp.oro_modelo_resultados WHERE conjunto <> 'validación'
ORDER BY conjunto, auc;

-- Dataset: mod_calibracion
--   bar: Prueba: probabilidad predicha y % real por decil de riesgo
SELECT decil, '% real de oferta única' AS serie, pct_real AS valor FROM workspace.dncp.oro_modelo_calibracion
UNION ALL
SELECT decil, 'probabilidad media predicha' AS serie, prob_media AS valor FROM workspace.dncp.oro_modelo_calibracion;

-- Dataset: mod_errores_tipo
--   bar: Prueba: % real y probabilidad media por tipo de entidad
SELECT grupo, '% real' AS serie, pct_real AS valor FROM workspace.dncp.oro_modelo_errores
WHERE dimension = 'tipo de entidad' AND llamados >= 200
UNION ALL
SELECT grupo, 'probabilidad media' AS serie, prob_media AS valor FROM workspace.dncp.oro_modelo_errores
WHERE dimension = 'tipo de entidad' AND llamados >= 200;

-- Dataset: mod_importancias
--   bar: Importancia de cada variable en el modelo (%)
SELECT variable, ROUND(100 * importancia, 1) AS importancia_pct FROM workspace.dncp.oro_modelo_importancias;

-- Dataset: mod_nuevos
--   table: Llamados de 2026 sin ofertas aún, con mayor probabilidad de oferta única
SELECT entidad, modalidad, categoria, ROUND(100 * prob_oferta_unica, 1) AS prob_pct, nivel_alerta
FROM workspace.dncp.oro_predicciones_oferta_unica
WHERE conjunto = 'nuevos' AND oferta_unica_real IS NULL
ORDER BY prob_oferta_unica DESC LIMIT 25;

