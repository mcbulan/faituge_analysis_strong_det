#!/usr/bin/env python3

import argparse, glob, json, os, itertools
import numpy as np

IMUS = ['Pelvis', 'T8', 'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot']
JOINTS = [('Pelvis', 'RightUpperLeg'), ('RightUpperLeg', 'RightLowerLeg'), ('RightLowerLeg', 'RightFoot'),
          ('Pelvis', 'LeftUpperLeg'), ('LeftUpperLeg', 'LeftLowerLeg'), ('LeftLowerLeg', 'LeftFoot'), ('Pelvis', 'T8')]
WIN_S = 10          # window length (sec), no conflict
BASE_S = 180        # personal baseline time (seconds)
LAMBDA = 10.0       # ridge ceza katsayisi (constant)
ALPHA = 0.5         # distilation mix: alpha*etiket + (1-alpha)*teacher
EXCLUDE = {'indoor_SDI03_Fatigue'}   # no RPE , 6 minutes


# ---------- yardimci ----------
def normq(q):
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)


def qrel(a, b):
    """conj(a)*b, wxyz sirasi varsayimi. Doner: w, vec (N,3)."""
    aw, av, bw, bv = a[:, 0], -a[:, 1:], b[:, 0], b[:, 1:]
    w = aw * bw - np.sum(av * bv, axis=1)
    v = aw[:, None] * bv + bw[:, None] * av + np.cross(av, bv)
    return w, v


def rel_angle(a, b):
    w, v = qrel(a, b)
    return 2 * np.arctan2(np.linalg.norm(v, axis=1), np.abs(w))


def dom_freq(sig, fs):
    s = sig - sig.mean()
    sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / fs)
    m = (f >= 1.0) & (f <= 4.5)
    return float(f[m][np.argmax(sp[m])]), float(sp[m].max() / (sp[m].sum() + 1e-12))


def band_ratio(sig, fs):
    s = sig - sig.mean()
    sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / fs)
    num = sp[(f >= 1.0) & (f <= 4.5)].sum()
    den = sp[(f >= 0.5) & (f <= 20.0)].sum() + 1e-12
    return float(num / den)


def imu_feats(acc, ori, fs):
    an = np.linalg.norm(acc, axis=1)
    out = {}
    out['rms'] = np.log(np.sqrt(np.mean((an - an.mean()) ** 2)) + 1e-6)
    out['p95'] = np.log(np.percentile(an, 95) + 1e-6)
    out['jerk'] = np.log(np.sqrt(np.mean(np.diff(an) ** 2)) * fs + 1e-6)
    out['band'] = band_ratio(an, fs)
    w, v = qrel(ori[:-1], ori[1:])
    spd = 2 * np.arctan2(np.linalg.norm(v, axis=1), np.abs(w)) * fs
    out['angspd_rms'] = np.log(np.sqrt(np.mean(spd ** 2)) + 1e-6)
    out['angspd_p95'] = np.log(np.percentile(spd, 95) + 1e-6)
    r22 = 1 - 2 * (ori[:, 1] ** 2 + ori[:, 2] ** 2)     # dikey eksen bileseni (siraya bagli, sabit ozellik)
    out['oriz_mean'] = float(r22.mean()); out['oriz_std'] = float(r22.std())
    return out


def compute_features(npz_path, fs):
    z = np.load(npz_path)
    keys = set(z.files)
    imus = [n for n in IMUS if f'acc_{n}' in keys and f'ori_{n}' in keys]
    acc = {n: z[f'acc_{n}'].astype(np.float64) for n in imus}
    ori = {n: normq(z[f'ori_{n}'].astype(np.float64)) for n in imus}
    n_rows = min(v.shape[0] for v in acc.values())
    W = int(WIN_S * fs)
    rows = []
    for w in range(n_rows // W):
        s = slice(w * W, (w + 1) * W)
        r = {'t_mid_s': (w + 0.5) * WIN_S, 't_frac': (w + 0.5) * W / n_rows}
        for n in imus:
            for k, v in imu_feats(acc[n][s], ori[n][s], fs).items():
                r[f'{n}__{k}'] = float(v)
        if 'Pelvis' in imus:
            f0, pr = dom_freq(np.linalg.norm(acc['Pelvis'][s], axis=1), fs)
            r['Pelvis__domfreq'] = f0; r['Pelvis__peakratio'] = pr
        for a, b in JOINTS:
            if a in imus and b in imus:
                ang = rel_angle(ori[a][s], ori[b][s])
                r[f'J_{a}_{b}__mean'] = float(ang.mean())
                r[f'J_{a}_{b}__range'] = float(np.percentile(ang, 95) - np.percentile(ang, 5))
        rows.append(r)
    return rows, n_rows / fs


def build_features(dirpath, out_csv):
    import csv
    allrows = []
    for p in sorted(glob.glob(os.path.join(dirpath, '*.npz'))):
        tag = os.path.basename(p)[:-4]
        if tag.endswith('.tmp') or tag in EXCLUDE:
            continue
        env = tag.split('_')[0]
        sub = tag.split('_')[1]
        fs = 128.0 if env == 'indoor' else 240.0
        rows, dur = compute_features(p, fs)
        for r in rows:
            r.update(tag=tag, env=env, sub=sub, dur_s=dur)
        allrows += rows
        print('ozellik:', tag, len(rows), 'pencere', flush=True)
    cols = []
    for r in allrows:
        for k in r:
            if k not in cols: cols.append(k)
    with open(out_csv, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader(); wr.writerows(allrows)


# ---------- model ----------
def ridge_fit(X, y, lam=LAMBDA):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    ym = y.mean()
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ b + ym


def rank(x):
    o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r


def spearman(x, y):
    if len(x) < 5: return np.nan
    a, b = rank(x), rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def wilcoxon_exact_greater(d):
    """single direction (d>0) full Wilcoxon signed order. count for n<=20 ."""
    d = np.asarray([x for x in d if np.isfinite(x) and x != 0.0])
    n = len(d)
    if n == 0: return np.nan
    r = rank(np.abs(d)) + 1
    # common order for matching abs values
    for v in np.unique(np.abs(d)):
        m = np.abs(d) == v
        r[m] = r[m].mean()
    obs = r[d > 0].sum()
    cnt = 0; tot = 2 ** n
    for mask in range(tot):
        s = 0.0
        for i in range(n):
            if mask >> i & 1: s += r[i]
        if s >= obs - 1e-9: cnt += 1
    return cnt / tot


def boot_ci(d, B=2000, seed=0):
    d = np.asarray([x for x in d if np.isfinite(x)])
    if len(d) < 3: return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = [np.median(rng.choice(d, len(d))) for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def personal_norm(df, cols):
    """Her deneyin kendi ilk BASE_S sn istatistigiyle normalizasyon."""
    X = df[cols].values.copy()
    base = df['t_mid_s'].values <= BASE_S
    mu = X[base].mean(0); sd = np.maximum(X[base].std(0), 0.05 * np.abs(mu) + 1e-6)
    return (X - mu) / sd


def rpe_series(rpe_csv):
    import csv
    d = {}
    for r in csv.DictReader(open(rpe_csv)):
        seq = json.loads(r['seq'].replace('(', '[').replace(')', ']'))
        d[(r['env'], r['sub'])] = [float(x) for x in seq]
    return d


def rpe_corr(df_test, pred, seq, shift):
    t = df_test['t_mid_s'].values
    xs, ys = [], []
    for k, v in enumerate(seq):
        tk = 90.0 * k + shift
        m = np.abs(t - tk) <= 45.0
        if m.sum() >= 3 and tk >= BASE_S:
            xs.append(pred[m].mean()); ys.append(v)
    return spearman(np.array(xs), np.array(ys)) if len(xs) >= 5 else np.nan


def run_env(df, env, rpe, log):
    df = df[df.env == env].reset_index(drop=True)
    subs = sorted(df['sub'].unique())
    meta = ['t_mid_s', 't_frac', 'tag', 'env', 'sub', 'dur_s']
    allcols = [c for c in df.columns if c not in meta]
    cols_ok = [c for c in allcols if df[c].notna().all()]       # features in all runner persons
    T_cols = cols_ok
    S1 = [c for c in cols_ok if c.startswith('Pelvis__')]
    S2 = S1 + [c for c in cols_ok if c.startswith('RightFoot__')]
    H = ['Pelvis__domfreq', 'Pelvis__rms']
    log(f'{env}: denek={len(subs)} ozellik T={len(T_cols)} S1={len(S1)} S2={len(S2)}')
    res = []
    for norm in ('global', 'personal'):
        Xn = {}
        for name, cols in (('T', T_cols), ('S1', S1), ('S2', S2), ('H', H)):
            Xn[name] = np.zeros((len(df), len(cols)))
        for s in subs:
            idx = np.where(df['sub'] == s)[0]
            for name, cols in (('T', T_cols), ('S1', S1), ('S2', S2), ('H', H)):
                Xn[name][idx] = personal_norm(df.iloc[idx], cols) if norm == 'personal' else df.iloc[idx][cols].values
        use = df['t_mid_s'].values > BASE_S       # training and evaluations t>BASE_S
        y = df['t_frac'].values
        for s in subs:
            te = np.where((df['sub'] == s) & use)[0]
            tr_subs = [u for u in subs if u != s]
            tr = np.where(df['sub'].isin(tr_subs) & use)[0]
            # teacher: test + for the training: ic LOSO OOF
            fT = ridge_fit(Xn['T'][tr], y[tr])
            pT_te = fT(Xn['T'][te])
            oof = np.zeros(len(tr))
            sub_tr = df['sub'].values[tr]
            for u in tr_subs:
                m = sub_tr == u
                oof[m] = ridge_fit(Xn['T'][tr][~m], y[tr][~m])(Xn['T'][tr][m])
            y_mix = ALPHA * y[tr] + (1 - ALPHA) * oof
            preds = {'T_teacher': pT_te,
                     'S1_scratch': ridge_fit(Xn['S1'][tr], y[tr])(Xn['S1'][te]),
                     'S1_distilled': ridge_fit(Xn['S1'][tr], y_mix)(Xn['S1'][te]),
                     'S2_scratch': ridge_fit(Xn['S2'][tr], y[tr])(Xn['S2'][te]),
                     'S2_distilled': ridge_fit(Xn['S2'][tr], y_mix)(Xn['S2'][te]),
                     'H_scratch': ridge_fit(Xn['H'][tr], y[tr])(Xn['H'][te])}
            seq = rpe.get((env, s))
            dte = df.iloc[te]
            for m, p in preds.items():
                res.append(dict(env=env, sub=s, norm=norm, model=m, rho=spearman(p, y[te]),
                                mae=float(np.mean(np.abs(p - y[te]))),
                                rpe_rho_A=rpe_corr(dte, p, seq, 0.0) if seq else np.nan,
                                rpe_rho_B=rpe_corr(dte, p, seq, 90.0) if seq else np.nan))
    return res


def summarize(res, env, log):
    import collections
    R = collections.defaultdict(dict)
    for r in res:
        if r['env'] == env: R[(r['norm'], r['model'])][r['sub']] = r
    subs = sorted(next(iter(R.values())).keys())
    lines = []
    def med(norm, model, key='rho'):
        v = [R[(norm, model)][s][key] for s in subs]; return np.nanmedian(v)
    for (norm, model) in sorted(R):
        lines.append(dict(env=env, kind='median', a=f'{norm}/{model}', n=len(subs), rho_med=round(med(norm, model), 3),
                          mae_med=round(med(norm, model, 'mae'), 3), rpeA_med=round(med(norm, model, 'rpe_rho_A'), 3),
                          rpeB_med=round(med(norm, model, 'rpe_rho_B'), 3),
                          n_rho_gt_0p3=int(sum(R[(norm, model)][s]['rho'] > 0.3 for s in subs))))
    contrasts = [('C1_personalization', ('personal', 'S1_scratch'), ('global', 'S1_scratch')),
                 ('C1b_personalization_distilled', ('personal', 'S1_distilled'), ('global', 'S1_distilled')),
                 ('C2_distillation', ('personal', 'S1_distilled'), ('personal', 'S1_scratch')),
                 ('C2b_distillation_S2', ('personal', 'S2_distilled'), ('personal', 'S2_scratch')),
                 ('C3_learned_vs_simple', ('personal', 'S1_distilled'), ('personal', 'H_scratch')),
                 ('C4_teacher_gap', ('personal', 'T_teacher'), ('personal', 'S1_distilled'))]
    for name, a, b in contrasts:
        d = np.array([R[a][s]['rho'] - R[b][s]['rho'] for s in subs])
        lo, hi = boot_ci(d)
        lines.append(dict(env=env, kind=name, a='/'.join(a), b='/'.join(b), n=len(subs),
                          n_a_better=int(np.sum(d > 0)), delta_med=round(float(np.nanmedian(d)), 3),
                          ci_lo=round(lo, 3), ci_hi=round(hi, 3), wilcoxon_p_greater=round(wilcoxon_exact_greater(d), 4)))
    return lines


def main():
    import csv
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.expanduser('~/extracted_v2'))
    ap.add_argument('--out', default=os.path.expanduser('~/pilot_out'))
    ap.add_argument('--rpe', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v2_rpe_table.csv'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    feat = os.path.join(a.out, 'features.csv')
    if not os.path.exists(feat):
        build_features(a.dir, feat)
    import pandas as pd
    df = pd.read_csv(feat)
    rpe = rpe_series(a.rpe) if os.path.exists(a.rpe) else {}
    logf = open(os.path.join(a.out, 'pilot_log.txt'), 'w')
    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    res, summ = [], []
    for env in ('outdoor', 'indoor'):
        if (df.env == env).any():
            r = run_env(df, env, rpe, log); res += r; summ += summarize(r, env, log)
    with open(os.path.join(a.out, 'pilot_results_subject.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
    cols = []
    for r in summ:
        for k in r:
            if k not in cols: cols.append(k)
    with open(os.path.join(a.out, 'pilot_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(summ)
    log('Bitti: ' + os.path.abspath(a.out))


if __name__ == '__main__':
    main()
