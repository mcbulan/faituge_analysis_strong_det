import os,sys,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore'); import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import *; os.chdir(AN)
import pilot_v2 as P
ref=pd.read_csv(os.path.join(PILOT,'pilot_results_subject.csv'))
rows=[]
for mf in (0.0,0.5):
    pr=pd.read_csv(f'preds_mf{mf}.csv')
    for (e,s,n,m),g in pr.groupby(['env','sub','norm','model']):
        rows.append(dict(mf=mf,env=e,sub=s,norm=n,model=m,rho=P.spearman(g.pred.values,g.t_frac.values),mae=float(np.mean(np.abs(g.pred-g.t_frac)))))
R=pd.DataFrame(rows); R.to_csv('subject_results_all.csv',index=False)
# verification
a=R[R.mf==0.0].merge(ref,on=['env','sub','norm','model'],suffixes=('','_ref'))
print('maks fark rho (yeniden uretim):',(a.rho-a.rho_ref).abs().max(),' n=',len(a))
def contrast(env,mf,A,B):
    ra=R[(R.mf==mf)&(R.env==env)&(R.norm==A[0])&(R.model==A[1])].set_index('sub').rho
    rb=R[(R.mf==mf)&(R.env==env)&(R.norm==B[0])&(R.model==B[1])].set_index('sub').rho
    d=(ra-rb).dropna().values
    lo,hi=P.boot_ci(d); return dict(env=env,mf=mf,A='/'.join(A),B='/'.join(B),n=len(d),n_A_better=int((d>0).sum()),delta_med=round(float(np.median(d)),3),ci_lo=round(lo,3),ci_hi=round(hi,3),p_one_sided=round(P.wilcoxon_exact_greater(d),4))
C=[]
for env in ('outdoor','indoor'):
    for mf in (0.0,0.5):
        C+= [contrast(env,mf,('personal','S1_scratch'),('global','S1_scratch')),
             contrast(env,mf,('personal','S1_distilled'),('personal','S1_scratch')),
             contrast(env,mf,('personal','S2_distilled'),('personal','S2_scratch')),
             contrast(env,mf,('personal','S1_distilled'),('personal','H_scratch')),
             contrast(env,mf,('personal','T_teacher'),('personal','S1_distilled')),
             contrast(env,mf,('personal','S1_distilled'),('personal','T_teacher'))]
C=pd.DataFrame(C); C.to_csv('contrasts_all.csv',index=False); pd.set_option('display.width',250); print(C.to_string())
M=R[R.norm=='personal'].groupby(['mf','env','model']).rho.agg(['median',lambda x:(x>0.3).sum(),'count']).round(3); print(M.to_string())
print(R[(R.mf==0.5)&(R.norm=='personal')&(R.model=='S1_distilled')][['env','sub','rho']].round(2).to_string())
