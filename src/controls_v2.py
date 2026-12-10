# control analysis after v2 pilot (Diccovery, not a previously recorded decision)
# input: pilot_out/features.csv (pilot_v2.py for output). Only numpy+pandas.
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k,'1')   # BLAS iplik cakismasini onler
import argparse, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_v2 as P

def run(df, env, rpe, base, lam, min_frac, models):
    P.BASE_S = base; P.LAMBDA = lam
    keep = (df['t_mid_s'] <= base) | (df['t_frac'] >= min_frac)   # keeps the baseline rows
    d = df[keep].reset_index(drop=True)
    res = P.run_env(d, env, rpe, lambda *a: None)
    r = pd.DataFrame(res)
    r = r[(r.norm == 'personal') & (r.model.isin(models))]
    out = []
    for m, g in r.groupby('model'):
        out.append(dict(env=env, base_s=base, lam=lam, min_frac=min_frac, model=m, n=len(g),
                        rho_med=round(g.rho.median(), 3), n_rho_gt_0p3=int((g.rho > 0.3).sum()),
                        mae_med=round(g.mae.median(), 3),
                        rpeA_med=round(g.rpe_rho_A.median(), 3), rpeA_n=int(g.rpe_rho_A.notna().sum()),
                        rpeB_med=round(g.rpe_rho_B.median(), 3)))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--rpe', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v2_rpe_table.csv'))
    a = ap.parse_args()
    df = pd.read_csv(a.feat)
    df = df[df['tag'] != 'indoor_SDI03_Fatigue'].reset_index(drop=True) if 'tag' in df else df
    rpe = P.rpe_series(a.rpe)
    models = ['S1_scratch', 'S1_distilled', 'S2_distilled', 'T_teacher', 'H_scratch']
    rows = []
    for env in ('outdoor', 'indoor'):
        # K0 reference, K1 only the late phase (t_frac>=0.5), K2 baseline sensivity, K3 lambda sensitivity
        for base, lam, mf in [(180, 10, 0.0), (180, 10, 0.5), (180, 10, 0.6), (120, 10, 0.0), (300, 10, 0.0),
                              (180, 1, 0.0), (180, 100, 0.0)]:
            rows += run(df, env, rpe, base, lam, mf, models); print(env, base, lam, mf, flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'controls_summary.csv'), index=False)
    print('Bitti:', a.out)
