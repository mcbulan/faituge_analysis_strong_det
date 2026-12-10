import sys,glob,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore'); import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import *; os.chdir(AN); import pilot_v2 as P
G=os.path.join(EXTRACTED,'outdoor_%s_garmin_Fatigue.csv')
def pcorr(x,y,z):
    rx,ry,rz=P.rank(x),P.rank(y),P.rank(z); A=np.c_[np.ones(len(z)),rz]
    ex=rx-A@np.linalg.lstsq(A,rx,rcond=None)[0]; ey=ry-A@np.linalg.lstsq(A,ry,rcond=None)[0]
    return float(np.corrcoef(ex,ey)[0,1])
pr=pd.read_csv('preds_mf0.0.csv'); pr=pr[(pr.env=='outdoor')&(pr.norm=='personal')&(pr.model=='S1_distilled')]
rows=[]
for s,g in pr.groupby('sub'):
    try: d=pd.read_csv(G%s)
    except Exception as e: continue
    if 'speed_ms' not in d or 'hr_bpm' not in d: rows.append(dict(sub=s,note='kolon yok '+','.join(d.columns))); continue
    n=len(d); tf=np.arange(n)/(n-1)
    sp=np.interp(g.t_frac.values,tf,pd.Series(d.speed_ms).rolling(10,min_periods=1,center=True).median().values)
    hr=np.interp(g.t_frac.values,tf,pd.Series(d.hr_bpm).rolling(10,min_periods=1,center=True).mean().values)
    t=g.t_frac.values; p=g.pred.values
    s1=d.speed_ms.values[int(.1*n):int(.4*n)]; s3=d.speed_ms.values[int(.7*n):]
    h1=d.hr_bpm.values[int(.1*n):int(.4*n)]; h3=d.hr_bpm.values[int(.7*n):]
    rows.append(dict(sub=s,speed_change_pct=100*(np.median(s3)/np.median(s1)-1),hr_change_bpm=np.median(h3)-np.median(h1),
        rho_pred_t=P.spearman(p,t),rho_pred_speed=P.spearman(p,sp),rho_pred_hr=P.spearman(p,hr),
        partial_pred_t_given_speed=pcorr(p,t,sp),partial_pred_hr_given_t=pcorr(p,hr,t),partial_pred_speed_given_t=pcorr(p,sp,t)))
R=pd.DataFrame(rows); R.to_csv('pace_control.csv',index=False); pd.set_option('display.width',250); print(R.round(2).to_string()); print(R.drop(columns=['note'],errors='ignore').median(numeric_only=True).round(3))
