import math, sys
import numpy as np
from dss_arima_core import load_workbook_data, data_quality_summary, base_kpis, analyze_sku, replenishment_for_sku
from motor_r1 import periodic_replenishment
w=load_workbook_data(sys.argv[1]); q=data_quality_summary(w)
assert (q['rows'],q['skus'],q['months'])==(1230,30,41)
print('Integridad OK:',q)
print('AS-IS:',base_kpis(w))
s=sorted(w.data.SKU.unique())[0]
a=analyze_sku(w,s)
assert len(a['best']['pred'])==12 and len(a['forecast'])==3
rep=replenishment_for_sku(w,s,float(a['forecast'].iloc[0]))
assert rep['nivel_objetivo']>=rep['punto_reorden'] and rep['compra_sugerida']>=0
for pred,lead,R,sigma,stock,lot,pend in [(30,20,30,4,10,5,0),(30,20,30,4,10,5,15),(0,15,31,0,5,1,0),(12,46,28,3,4,2,0)]:
    target=pred/30*(lead+R)+2.46*sigma*math.sqrt((lead+R)/30)
    pos=stock+pend
    qty=math.ceil(max(0,target-pos)/lot)*lot if pos<=target else 0
    got=periodic_replenishment(pred,lead,R,sigma,stock,lot,pend)
    assert math.isclose(got['nivel_objetivo'],target) and got['compra_sugerida']==qty
for x in [-1,float('nan')]:
    try: periodic_replenishment(x,20,30,4,10,5); raise AssertionError('No rechazó dato inválido')
    except ValueError: pass
print('Pronóstico, fórmula R1, tránsito y rechazo de parámetros inválidos: OK')
print('Prueba funcional; no equivale a V5 completa.')
