# heart rate and pace : does indicator has progress information beyond HR
import sys,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore'); import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import *; os.chdir(AN); import pilot_v2 as P
G=os.path.join(EXTRACTED,'outdoor_%s_garmin_Fatigue.csv')
def resid(x,Z):
    A=np.c_[np.ones(len(x))]+0
    A=np.c_[A,Z]
    return x-A@np.linalg.lstsq(A,x,rcond=None)[0]
def pc(x,y,Z):
    Z=np.column_stack([P.rank(z) for z in Z]); return float(np.corrcoef(resid(P.rank(x),Z),resid(P.rank(y),Z))[0,1])
pr=pd.read_csv('preds_mf0.0.csv'); pr=pr[(pr.env=='outdoor')&(pr.norm=='personal')&(pr.model=='S1_distilled')]
rows=[]
for s,g in pr.groupby('sub'):
    try: d=pd.read_csv(G%s)
    except Exception: continue
    if 'speed_ms' not in d or 'hr_bpm' not in d: continue
    n=len(d); tf=np.arange(n)/(n-1)
    sp=np.interp(g.t_frac.values,tf,pd.Series(d.speed_ms).rolling(10,min_periods=1,center=True).median().values)
    hr=np.interp(g.t_frac.values,tf,pd.Series(d.hr_bpm).rolling(10,min_periods=1,center=True).mean().values)
    t=g.t_frac.values; p=g.pred.values
    late=t>=0.5
    rows.append(dict(sub=s,rho_hr_t=P.spearman(hr,t),rho_speed_t=P.spearman(sp,t),rho_pred_t=P.spearman(p,t),
      pc_pred_t_given_hr=pc(p,t,[hr]),pc_pred_t_given_hr_speed=pc(p,t,[hr,sp]),
      late_rho_hr_t=P.spearman(hr[late],t[late]),late_rho_pred_t=P.spearman(p[late],t[late]),
      late_pc_pred_t_given_hr_speed=pc(p[late],t[late],[hr[late],sp[late]])))
R=pd.DataFrame(rows); R.to_csv('hr_beyond_control.csv',index=False)
print(R.round(2).to_string()); print(R.median(numeric_only=True).round(3)); print(len(R))
print('n pred beats hr whole', (R.rho_pred_t>R.rho_hr_t.abs()).sum(), 'late', (R.late_rho_pred_t>R.late_rho_hr_t.abs()).sum())
