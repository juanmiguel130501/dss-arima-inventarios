from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dss_arima_core import (
    DEFAULT_TEST_MONTHS,
    TARGET_MAPE,
    TARGET_SERVICE,
    analyze_sku,
    base_kpis,
    batch_analyze,
    batch_summary,
    data_quality_summary,
    dynamic_targets,
    error_ranking,
    load_workbook_data,
    replenishment_for_sku,
    report_excel_bytes,
    sku_catalog,
)

BASE_DIR = Path(__file__).resolve().parent
st.set_page_config(
    page_title="DSS ARIMA · Inventarios Metalmecánicos",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.15rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {background:#F7FAFC;border:1px solid #DCE6EE;padding:14px;border-radius:12px;}
.small-note {font-size:0.88rem;color:#5F6F7F;}
.ok {color:#137333;font-weight:700}.warn {color:#A15C00;font-weight:700}.bad {color:#B3261E;font-weight:700}
</style>
""",
    unsafe_allow_html=True,
)

st.title("DSS de Pronóstico y Reposición de Inventarios")
st.caption("ARIMA · Punto de reorden · Stock de seguridad · KPIs · Alertas · Base oficial de 41 meses · R1")


@st.cache_resource(show_spinner=False)
def load_custom_workbook(raw: bytes):
    return load_workbook_data(raw)


with st.sidebar:
    st.header("Acceso")
    role = st.selectbox("Perfil de usuario", ["Gerencia", "Compras", "Almacén", "Analista"])
    st.caption("Control por perfil del prototipo académico; no sustituye autenticación corporativa.")
    st.divider()
    uploaded = st.file_uploader(
        "Base oficial Excel (.xlsx)",
        type=["xlsx"],
        help="Sube BASE DE DATOS.xlsx localmente. No se incluye información empresarial en el repositorio.",
    )

if uploaded is None:
    st.info("Carga BASE DE DATOS.xlsx (41 meses). La base confidencial no está incluida en el paquete.")
    st.stop()
raw=uploaded.getvalue()
try:
    wb=load_custom_workbook(raw)
except Exception as e:
    st.error(f"Base rechazada: {e}")
    st.stop()
source_label="Base cargada por usuario · R1"
base_key=hashlib.sha256(raw).hexdigest()
if st.session_state.get("active_base") != base_key:
    st.session_state.pop("custom_batch_result",None)
    st.session_state["active_base"]=base_key
st.warning("R1 experimental: no es evidencia de reducción real de quiebres. Lead time registrado provisional; tránsito sin conciliar no se incorpora automáticamente.")

kpi = base_kpis(wb)
quality = data_quality_summary(wb)
targets = dynamic_targets(wb)
catalog = sku_catalog(wb)

allowed = {
    "Gerencia": ["Inicio", "Pronóstico ARIMA", "KPIs", "Análisis completo", "Reportes"],
    "Compras": ["Inicio", "Pronóstico ARIMA", "Reposición", "Alertas", "Análisis completo", "Reportes"],
    "Almacén": ["Inicio", "Reposición", "Alertas", "KPIs"],
    "Analista": ["Inicio", "Datos", "Pronóstico ARIMA", "Reposición", "Alertas", "KPIs", "Análisis completo", "Reportes"],
}
page = st.sidebar.radio("Módulo", allowed[role])

st.sidebar.divider()
st.sidebar.write(f"**Fuente:** {source_label}")
st.sidebar.write(f"**Base:** {quality['skus']} SKU · {quality['months']} meses · {quality['rows']:,} registros")
st.sidebar.write(f"**Periodo:** {quality['period_start']:%b %Y} – {quality['period_end']:%b %Y}")
st.sidebar.write(f"**Validación:** rolling-origin de {DEFAULT_TEST_MONTHS} meses")
st.sidebar.write("**Meta predictiva:** MAPE < 15 %")
st.sidebar.write("**Meta servicio:** ≥ 99.3 %")


def sku_selector(label="SKU"):
    opts = catalog["SKU"].astype(str).tolist()
    return st.selectbox(
        label,
        opts,
        format_func=lambda x: f"{x} · {catalog.loc[catalog['SKU'].eq(x), 'Producto'].iloc[0]}",
    )


@st.cache_data(show_spinner="Calculando ARIMA para la base cargada...")
def analyze_custom_cached(sku: str, key: str):
    # key fuerza la invalidación del caché cuando cambia la base subida.
    return analyze_sku(wb, sku, test_months=DEFAULT_TEST_MONTHS, forecast_months=3)


def get_analysis(sku: str):
    return analyze_custom_cached(sku, base_key)


# ---------------- Inicio ----------------
if page == "Inicio":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demanda total", f"{kpi['demand']:,.0f} und")
    c2.metric("Stockouts históricos", f"{kpi['stockouts']}")
    c3.metric("Demanda insatisfecha", f"{kpi['unmet']:,.0f} und")
    c4.metric("Nivel de servicio", f"{kpi['service']*100:.2f}%", delta=f"Meta {TARGET_SERVICE*100:.1f}%")

    st.subheader("Flujo de decisión del DSS")
    st.markdown("**Datos → preparación de SKU → ARIMA → demanda durante L+R → stock de seguridad → nivel objetivo S → posición de inventario → alertas/KPIs → decisión de compras**")

    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.markdown("#### Línea base de la ventana cargada")
        st.dataframe(
            pd.DataFrame({
                "Indicador": ["Demanda total", "Ventas atendidas", "Demanda insatisfecha", "Stockouts", "Nivel de servicio"],
                "Valor": [f"{kpi['demand']:.0f}", f"{kpi['sales']:.0f}", f"{kpi['unmet']:.0f}", f"{kpi['stockouts']}", f"{kpi['service']*100:.2f}%"],
            }),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Los indicadores muestran 41 meses históricos. La evaluación retrospectiva utiliza los últimos 12 meses; meta de quiebres: máximo 5 frente a 8 históricos en ese horizonte.")
    with col2:
        st.markdown("#### Calidad de datos")
        st.dataframe(
            pd.DataFrame({
                "Control": ["Registros", "SKU", "Meses", "Duplicados SKU-mes", "Faltantes críticos"],
                "Resultado": [quality['rows'], quality['skus'], quality['months'], quality['duplicates_sku_month'], quality['missing_critical']],
            }),
            hide_index=True,
            use_container_width=True,
        )
        if quality['duplicates_sku_month'] == 0 and quality['missing_critical'] == 0:
            st.success("La base cumple los controles estructurales principales.")



# ---------------- Datos ----------------
elif page == "Datos":
    st.subheader("Datos históricos y selección de SKU")
    st.write("El DSS valida la estructura antes de utilizar el motor predictivo.")
    st.dataframe(catalog, use_container_width=True, hide_index=True)
    st.download_button("Descargar catálogo CSV", catalog.to_csv(index=False).encode("utf-8-sig"), "catalogo_sku.csv", "text/csv")

# ---------------- Pronóstico ----------------
elif page == "Pronóstico ARIMA":
    st.subheader("Pronóstico ARIMA por SKU")
    st.caption(f"Calibración interna sobre los primeros 29 meses; evaluación rolling-origin de {DEFAULT_TEST_MONTHS} meses. La ventana ya fue explorada; no es una prueba independiente.")
    sku = sku_selector()
    a = get_analysis(sku)
    best = a["best"]
    series = a["series"]
    forecast = a["forecast"]
    dg = a["diagnostics"]

    mode_label = {"none": "Serie original", "log1p": "Transformación log1p"}.get(best["mode"], best["mode"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ARIMA seleccionado", str(tuple(best["order"])))
    c2.metric("MAPE rolling-origin", f"{best['mape']:.2f}%", delta="Cumple meta" if best['mape'] < TARGET_MAPE else "Meta pendiente")
    c3.metric("WMAPE", f"{best['wmape']:.2f}%")
    c4.metric("Tratamiento", mode_label)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name="Demanda histórica"))
    fig.add_trace(go.Scatter(x=a["validation_index"], y=best["pred"], mode="lines+markers", name="Predicción test", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, mode="lines+markers", name="Forecast", line=dict(dash="dash")))
    fig.update_layout(height=430, xaxis_title="Periodo", yaxis_title="Demanda (unidades)", legend_orientation="h", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Fallbacks en evaluación: {best['fallbacks']} · Borde final: {best['borde_final']}")
    if best["fallback_reasons"]: st.write(best["fallback_reasons"])
    if a["future_fallbacks"]: st.warning("Se utilizó el respaldo en el pronóstico futuro."); st.write(a["future_fallbacks"])
    st.markdown("#### Candidatos evaluados (solo entrenamiento)")
    st.dataframe(a["top_candidates"].style.format({"MAPE_%":"{:.2f}", "WMAPE_%":"{:.2f}", "MAE":"{:.2f}", "RMSE":"{:.2f}"}), hide_index=True, use_container_width=True)
    st.markdown("#### Diagnóstico de la serie")
    cv = dg.get("cv")
    cv_txt = "N/D" if cv is None or not np.isfinite(cv) else f"{cv:.2f}"
    st.write(f"Observaciones: **{int(dg['n'])}** · CV: **{cv_txt}** · Meses con cero: **{dg['zero_ratio']*100:.1f}%** · Rango: **{dg['min']:.0f}–{dg['max']:.0f} und**")

# ---------------- Reposición ----------------
elif page == "Reposición":
    st.subheader("Reposición periódica R1: nivel objetivo y stock de seguridad")
    sku = sku_selector()
    a = get_analysis(sku)
    fm1 = float(a["forecast"].iloc[0])
    if a["future_fallbacks"]: st.warning("Pronóstico futuro con método de respaldo; revisar antes de comprar.")
    if a["diagnostics"]["std"]<1e-10: st.warning("Serie constante: pronóstico constante; requiere revisión del usuario.")
    pending=st.number_input("Pedidos en tránsito confirmados (unidades)",min_value=0,step=1,value=0,key=f"pending_{base_key}_{sku}",help="Usar solo cantidades verificadas. Cero por defecto reproduce el supuesto principal R1; no significa ausencia real de pedidos.")
    rep = replenishment_for_sku(wb, sku, fm1, pending=pending)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast próximo mes", f"{fm1:.1f} und")
    c2.metric("Demanda durante lead time", f"{float(rep['demanda_lead_time']):.1f} und")
    c3.metric("Stock seguridad", f"{float(rep['stock_seguridad']):.0f} und")
    c4.metric("Nivel objetivo S", f"{float(rep['nivel_objetivo']):.1f} und")

    c5, c6, c7 = st.columns(3)
    stock = rep.get("stock_actual")
    suggested = rep.get("compra_sugerida")
    c5.metric("Stock actual", "N/D" if stock is None or not np.isfinite(float(stock)) else f"{float(stock):.0f} und")
    c6.metric("Lead time", f"{float(rep['lead_time']):.0f} días")
    c7.metric("Compra sugerida", "N/D" if suggested is None or not np.isfinite(float(suggested)) else f"{float(suggested):.0f} und")

    c8,c9,c10=st.columns(3)
    c8.metric("Posición de inventario",f"{rep['posicion_inventario']:.0f} und")
    c9.metric("Periodo de protección",f"{rep['periodo_proteccion']:.1f} días")
    c10.metric("Punto de reorden informativo",f"{rep['punto_reorden']:.1f} und")
    st.caption(f"Revisión mensual: {rep['revision_dias']} días; demanda hasta próxima revisión: {rep['demanda_revision']:.1f} und. La compra se calcula con S − posición, redondeada al lote.")
    estado = rep.get("estado", "")
    if estado == "REPOSICIÓN INMEDIATA":
        st.error(f"🔴 {estado}: la posición de inventario es inferior al nivel objetivo de protección.")
    elif estado == "VIGILAR":
        st.warning("🟠 VIGILAR: la posición de inventario se encuentra próxima al nivel objetivo.")
    elif estado == "OK":
        st.success("🟢 OK: posición por encima del umbral preventivo.")
    else:
        st.info(str(estado))
    st.caption("La recomendación apoya la decisión; la orden de compra continúa siendo responsabilidad del usuario.")

# ---------------- Alertas ----------------
elif page == "Alertas":
    st.subheader("Alertas y recomendaciones")
    result=st.session_state.get("custom_batch_result",pd.DataFrame())
    if result.empty:
        st.info("Ejecuta Análisis completo para obtener alertas R1. No se usan alertas históricas como recomendaciones actuales.")
    else:
        cols=["SKU","Producto","Stock_Actual","Posicion_Inventario","Nivel_Objetivo","Estado","Compra_Sugerida","Fallbacks_Test","Fallbacks_Futuro","Error"]
        st.dataframe(result[[c for c in cols if c in result.columns]],hide_index=True,use_container_width=True)
        st.caption("Análisis masivo sin tránsito confirmado; la revisión individual permite introducirlo manualmente.")

# ---------------- KPIs ----------------
elif page == "KPIs":
    st.subheader("KPIs de la ventana de 41 meses")
    c1, c2, c3 = st.columns(3)
    c1.metric("Stockouts base", f"{kpi['stockouts']}", delta=f"Meta derivada ≤ {targets['stockouts_target']}")
    c2.metric("Demanda insatisfecha", f"{kpi['unmet']:.0f}")
    c3.metric("Nivel de servicio", f"{kpi['service']*100:.2f}%", delta="Meta ≥ 99.3%")

    d12=wb.data[wb.data.Periodo>=pd.Timestamp("2025-06-01")]
    st.write("**Horizonte de evaluación (12 meses):**",f"{int((d12['Demanda Insatisfecha']>0).sum())} quiebres; {d12['Demanda Insatisfecha'].sum():.0f} unidades no atendidas; servicio {100*d12['Unit'].sum()/d12['Demanda (Und)'].sum():.2f}%. Meta: ≤5 quiebres.")
    st.markdown("#### Coherencia con la tesis")
    st.write("La reducción objetivo de stockouts se mantiene en **≥30 %**. La demanda insatisfecha y el inventario promedio se controlan como métricas complementarias. El nivel de servicio mantiene la meta de **≥99.3 %** y el MAPE la meta de **<15 %**.")
    st.info("Los KPIs de esta pantalla son línea base de 41 meses; no se presentan como impacto real posterior a una implementación empresarial.")

# ---------------- Análisis completo ----------------
elif page == "Análisis completo":
    st.subheader("Análisis completo de los 30 SKU")
    if "custom_batch_result" not in st.session_state:
        st.info("Ejecuta los 30 SKU una vez. Los resultados quedarán en la sesión.")
        if st.button("Ejecutar análisis de los 30 SKU", type="primary"):
            with st.spinner("Procesando los 30 SKU..."):
                st.session_state["custom_batch_result"] = batch_analyze(wb, only_critical=False, test_months=DEFAULT_TEST_MONTHS)
    result = st.session_state.get("custom_batch_result", pd.DataFrame())
    summary = batch_summary(result) if not result.empty else {}

    if isinstance(result, pd.DataFrame) and not result.empty:
        display_cols = [c for c in result.columns if c not in ["Actual_Test", "Pred_Test"]]
        st.dataframe(result[display_cols], hide_index=True, use_container_width=True)
        if summary:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ejecución técnica", f"{summary['tasa_ejecucion_pct']:.1f}%", delta=summary['cp4_estado_tecnico'])
            c2.metric("SKU con MAPE <15%", f"{summary['sku_mape_lt15']}/{summary['sku_analizados']}")
            c3.metric("MAPE promedio", f"{summary['mape_promedio']:.2f}%", delta=summary['estado_meta_predictiva'])
            c4.metric("WMAPE global", f"{summary['wmape_global']:.2f}%")
            st.caption("El logro técnico del motor y la meta predictiva son criterios distintos. El DSS reporta ambos sin modificar resultados para forzar la meta.")

            st.markdown("#### SKU que más elevan el error")
            rank = result.dropna(subset=["MAPE_%"]).sort_values("MAPE_%", ascending=False)
            rank_cols = [c for c in ["SKU", "Producto", "MAPE_%", "WMAPE_%", "MAE", "RMSE", "Tratamiento", "ARIMA", "CV_Demanda", "Porc_Ceros"] if c in rank.columns]
            st.dataframe(rank[rank_cols].head(10).style.format({"MAPE_%":"{:.2f}", "WMAPE_%":"{:.2f}", "MAE":"{:.2f}", "RMSE":"{:.2f}"}), hide_index=True, use_container_width=True)

        st.download_button("Descargar resultados CSV", result[display_cols].to_csv(index=False).encode("utf-8-sig"), "resultado_dss_arima_41m_R1.csv", "text/csv")

# ---------------- Reportes ----------------
elif page == "Reportes":
    st.subheader("Reportes")
    st.download_button("Línea base CSV", pd.DataFrame([kpi]).to_csv(index=False).encode("utf-8-sig"), "kpis_linea_base_41m_R1.csv", "text/csv")
    st.download_button("Catálogo SKU CSV", catalog.to_csv(index=False).encode("utf-8-sig"), "catalogo_sku_41m_R1.csv", "text/csv")
    result = st.session_state.get("custom_batch_result", pd.DataFrame())
    if not result.empty:
        st.download_button("Resultados R1 CSV", result.to_csv(index=False).encode("utf-8-sig"), "resultado_dss_arima_41m_R1.csv", "text/csv")
        st.download_button("Reporte Excel R1", report_excel_bytes(wb,result), "reporte_R1.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.caption("Ejecuta primero el análisis completo para generar el reporte.")

st.divider()
st.caption("DSS académico R1 de pronóstico y reposición · Proyecto autónomo para Visual Studio/VS Code y despliegue web estable.")
