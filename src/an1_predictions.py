# Sandbox part
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import *; os.chdir(AN)
import pilot_v2 as P
df0=pd.read_csv(os.path.join(PILOT,'features.csv')); df0=df0[df0.tag!='indoor_SDI03_Fatigue']
rpe=P.rpe_series(os.path.join(WORK,'v2_rpe_table.csv'))

def preds_env(df, env, min_frac=0.0):
    keep=(df.t_mid_s<=P.BASE_S)|(df.t_frac>=min_frac)
    df=df[(df.env==env)&keep].reset_index(drop=True)
    subs=sorted(df['sub'].unique()); meta=['t_mid_s','t_frac','tag','env','sub','dur_s']
    cols_ok=[c for c in df.columns if c not in meta and df[c].notna().all()]
    S1=[c for c in cols_ok if c.startswith('Pelvis__')]; S2=S1+[c for c in cols_ok if c.startswith('RightFoot__')]; H=['Pelvis__domfreq','Pelvis__rms']
    sets={'T':cols_ok,'S1':S1,'S2':S2,'H':H}; out=[]
    use=df.t_mid_s.values>P.BASE_S; y=df.t_frac.values
    for norm in ('global','personal'):
        Xn={k:np.zeros((len(df),len(c))) for k,c in sets.items()}
        for s in subs:
            idx=np.where(df['sub']==s)[0]
            for k,c in sets.items():
                Xn[k][idx]=P.personal_norm(df.iloc[idx],c) if norm=='personal' else df.iloc[idx][c].values
        for s in subs:
            te=np.where((df['sub']==s)&use)[0]; trs=[u for u in subs if u!=s]
            tr=np.where(df['sub'].isin(trs)&use)[0]
            pT=P.ridge_fit(Xn['T'][tr],y[tr])(Xn['T'][te]); oof=np.zeros(len(tr)); st=df['sub'].values[tr]
            for u in trs:
                m=st==u; oof[m]=P.ridge_fit(Xn['T'][tr][~m],y[tr][~m])(Xn['T'][tr][m])
            ym=P.ALPHA*y[tr]+(1-P.ALPHA)*oof
            pr={'T_teacher':pT,'S1_scratch':P.ridge_fit(Xn['S1'][tr],y[tr])(Xn['S1'][te]),
                'S1_distilled':P.ridge_fit(Xn['S1'][tr],ym)(Xn['S1'][te]),
                'S2_scratch':P.ridge_fit(Xn['S2'][tr],y[tr])(Xn['S2'][te]),
                'S2_distilled':P.ridge_fit(Xn['S2'][tr],ym)(Xn['S2'][te]),
                'H_scratch':P.ridge_fit(Xn['H'][tr],y[tr])(Xn['H'][te])}
            for m,p in pr.items():
                out.append(pd.DataFrame(dict(env=env,sub=s,norm=norm,model=m,t_mid_s=df.t_mid_s.values[te],t_frac=y[te],pred=p)))
    return pd.concat(out,ignore_index=True)

if __name__=='__main__':
    for mf in (0.0,0.5):
        pr=pd.concat([preds_env(df0,e,mf) for e in ('outdoor','indoor')],ignore_index=True)
        pr.to_csv(f'preds_mf{mf}.csv',index=False); print('ok',mf,len(pr),flush=True)
