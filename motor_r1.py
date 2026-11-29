"""Motor predictivo R1: extraído del script V5.1-R1.
La política usa la misma fórmula del experimento, con tránsito confirmado opcional.
"""
import math
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
Z=2.46
ORDERS=[(0,0,0),(1,0,0),(0,0,1),(1,1,0),(0,1,1),(1,1,1)]
# Rejilla inicial: 12 candidatos. Una expansion de hasta 12 candidatos si hay borde.
ARIMA0=[(o,m) for o in ORDERS for m in ('none','log1p')]
ARIMA1=[(o,m) for o in [(2,0,0),(0,0,2),(2,1,0),(0,1,2),(2,0,1),(1,0,2)] for m in ('none','log1p')]
ALPHA0=np.linspace(.1,.9,12).tolist()
ALPHA1=np.r_[np.linspace(.01,.09,6),np.linspace(.91,.99,6)].tolist()

def forecast(method,y,param):
    y=np.asarray(y,float); fallback=0; forecast.last_reason=""
    if method=='NAIVE': p=y[-1]
    elif method=='DRIFT': p=y[-1]+(y[-1]-y[0])/(len(y)-1)
    elif method=='ETS_SES':
        p=y[0]
        for a in y[1:]: p=param*a+(1-param)*p
    elif method=='CROSTON':
        ix=np.flatnonzero(y>0)
        if not len(ix): return 0.,0
        q=y[ix[0]]; gap=ix[0]+1; prev=ix[0]
        for j in ix[1:]:
            q=param*y[j]+(1-param)*q; gap=param*(j-prev)+(1-param)*gap; prev=j
        p=q/gap
    else:
        order,mode=param; a=np.log1p(y) if mode=='log1p' else y
        try:
            if np.std(a)<1e-10: return float(y[-1]),0
            fit=ARIMA(a,order=order,trend=None,enforce_stationarity=False,enforce_invertibility=False).fit(method_kwargs={'warn_convergence':False,'maxiter':100})
            p=float(fit.forecast(1)[0]); p=float(np.expm1(p)) if mode=='log1p' else p
            if not np.isfinite(p) or not fit.mle_retvals.get('converged',True): raise ArithmeticError('ajuste no convergente/no finito')
        except Exception as e:
            p=float(np.mean(y[-3:])); fallback=1; forecast.last_reason=f"{type(e).__name__}: {e}"
    if not np.isfinite(p): raise ArithmeticError('Pronostico no finito')
    return max(0.,float(p)),fallback

def metrics(a,p):
    a=np.asarray(a,float); p=np.asarray(p,float); e=np.abs(a-p); nz=a>0
    return (float(np.mean(e[nz]/a[nz])*100) if nz.any() else np.nan, float(e.sum()/a.sum()*100) if a.sum()>0 else np.nan,float(e.mean()),float(np.sqrt(np.mean(e**2))))

def is_edge(method,p,stage):
    if method=='ARIMA_DSS': return max(p[0][0],p[0][2]) >= (2 if stage else 1)
    return np.isclose(p,.01 if stage else .1) or np.isclose(p,.99 if stage else .9)

def calibrate(method,series,seed):
    if method in ('NAIVE','DRIFT'): return None,[],False
    grids=(ARIMA0,ARIMA1) if method=='ARIMA_DSS' else (ALPHA0,ALPHA1)
    rng=np.random.default_rng(seed); records=[]; best=None
    for stage,grid in enumerate(grids):
        for idx in rng.permutation(len(grid)):
            param=grid[int(idx)]; a=[]; p=[]; fb=0
            for j in range(25,29): # cuatro origenes internos, solo entrenamiento
                v,f=forecast(method,series[:j],param); a.append(series[j]);p.append(v);fb+=f
            m,w,ma,r=metrics(a,p)
            # Misma regla de seleccion, igual numero maximo de candidatos para modelos ajustables.
            score=(fb, m if np.isfinite(m) else float('inf'),w if np.isfinite(w) else float('inf'),r,str(param))
            records.append(dict(Etapa=stage,Parametro=str(param),MAPE=m,WMAPE=w,MAE=ma,RMSE=r,Fallbacks=fb))
            if best is None or score<best[0]: best=(score,param)
        if stage==0 and not is_edge(method,best[1],0): break
    # Si se expandio y persiste un optimo en el maximo, registrar; no mas ajuste.
    edge=bool(is_edge(method,best[1],stage))
    return best[1],records,edge


def periodic_replenishment(pred, lead, review_days, sigma, stock, lot, pending=0):
    vals=np.asarray([pred,lead,review_days,sigma,stock,lot,pending],float)
    if not np.isfinite(vals).all() or min(pred,sigma,stock,pending)<0 or min(lead,review_days,lot)<=0 or lot%1!=0:
        raise ValueError("Parámetros de reposición inválidos; no se emite recomendación")
    horizon=lead+review_days
    dlt=pred/30*lead
    dr=pred/30*review_days
    ss=Z*sigma*math.sqrt(horizon/30)
    target=dlt+dr+ss
    pos=stock+pending
    qty=math.ceil(max(0.,target-pos)/lot)*lot if pos<=target else 0.
    return dict(demanda_lead_time=dlt, demanda_revision=dr, stock_seguridad=ss,
                punto_reorden=dlt+Z*sigma*math.sqrt(lead/30), nivel_objetivo=target,
                posicion_inventario=pos, compra_sugerida=int(qty), periodo_proteccion=horizon)
