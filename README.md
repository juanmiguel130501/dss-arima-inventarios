# DSS ARIMA · R1 · 41 meses
Versión experimental del DSS que incorpora la política de reposición periódica probada en V5.1-R1. Conserva ARIMA como motor predictivo y la interfaz Streamlit del prototipo. No se incluye la base empresarial ni resultados precalculados anteriores.

## Ejecutar localmente (Windows / VS Code)
1. Extraer el ZIP en una carpeta nueva; guardar la versión anterior.
2. Abrir esa carpeta en VS Code y su terminal. Usar Python 3.12.
3. Ejecutar `python -m pip install -r requirements.txt`.
4. Ejecutar `python -m streamlit run app.py`.
5. Cargar `BASE DE DATOS.xlsx` en la barra lateral. No publicar el Excel en repositorios públicos.
6. Elegir Compras → Reposición; seleccionar un SKU. Análisis completo genera alertas y reportes.

## Política R1
- Calibración ARIMA en 29 meses (enero 2023–mayo 2025), cuatro orígenes internos, evaluación rodante de 12 meses (junio 2025–mayo 2026). Rejilla, criterio de selección y fallback (media de tres meses) tomados del script R1. Los 12 meses ya fueron explorados; evaluación retrospectiva.
- Lead time: mediana de la columna registrada de órdenes recibidas antes de junio 2025; discrepancias de fechas pendientes. No se elige según el resultado.
- R: días calendario del mes a revisar; horizonte L+R. Stock de seguridad = 2.46 × desviación histórica × raíz((L+R)/30). Nivel objetivo = forecast mensual × (L+R)/30 + stock de seguridad. Posición = stock actual + tránsito confirmado. Compra = máximo(0, nivel objetivo − posición), redondeado hacia arriba al lote. ROP original se conserva como indicador informativo, no como disparador principal.
- Tránsito por defecto 0 (supuesto de evaluación principal, no hecho observado); permitir cantidad confirmada manualmente en reposición individual. Análisis masivo usa cero. No usar fechas en conflicto para sumar pedidos automáticamente.
- Se rechazan faltantes, negativos, duplicados, meses ausentes y estructura incoherente en demanda/inventario. Serie constante se maneja con pronóstico constante. Faltan las pruebas V5.2–V5.8 de la versión R1.
- R1 fue propuesta después de observar V5.1; conservar los resultados anteriores. No se acredita reducción real de quiebres ni cumplimiento del 30% frente a Naive bajo igual política. Mayor inventario debe evaluarse. Requiere validación adicional y aprobación humana.

## Verificación
`python verificar_r1.py "ruta/a/BASE DE DATOS.xlsx"` verifica integridad, un pronóstico con 12 meses y equivalencia algebraica de la reposición con V5.1-R1. La prueba no es una validación completa del sistema ni despliegue. La interfaz requiere Streamlit.
