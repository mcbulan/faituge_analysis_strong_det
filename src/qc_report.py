#!/usr/bin/env python3

import argparse, glob, json, os
import numpy as np

WIN_S = 30
IMUS = ['Pelvis', 'T8', 'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot']


def rank(x):
    o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5: return np.nan
    a, b = rank(x[ok]), rank(y[ok])
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def dom_freq(sig, fs, lo=1.0, hi=4.5):
    s = sig - sig.mean()
    sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / fs)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(sp[m])]), float(sp[m].max() / (sp[m].sum() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='./extracted')
    ap.add_argument('--out', default='./qc_out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    subj, wins = [], []
    for p in sorted(glob.glob(os.path.join(a.dir, '*.npz'))):
        tag = os.path.basename(p)[:-4]
        if tag.endswith('.tmp'): continue
        env = tag.split('_')[0]
        fs = 128.0 if env == 'indoor' else 240.0
        z = np.load(p)
        keys = list(z.files)
        acc = {n: z[f'acc_{n}'] for n in IMUS if f'acc_{n}' in keys}
        ori = {n: z[f'ori_{n}'] for n in IMUS if f'ori_{n}' in keys}
        n_rows = max(v.shape[0] for v in acc.values())
        nan_frac = float(np.mean([np.isnan(v).mean() for v in acc.values()]))
        qn = [float(np.abs(np.linalg.norm(v, axis=1) - 1).mean()) for v in ori.values()]
        gyr_n = len([k for k in keys if k.startswith('gyr_')])
        subj.append(dict(tag=tag, env=env, fs=fs, rows=n_rows, dur_s=round(n_rows / fs, 1), n_acc=len(acc), n_ori=len(ori),
                         n_gyr=gyr_n, nan_frac=round(nan_frac, 5), quat_norm_err=round(float(np.mean(qn)), 5),
                         acc_norm_mean=round(float(np.mean([np.linalg.norm(v, axis=1).mean() for v in acc.values()])), 4)))
        W = int(WIN_S * fs)
        for w in range(n_rows // W):
            s = slice(w * W, (w + 1) * W)
            row = dict(tag=tag, env=env, t_mid_s=(w + 0.5) * WIN_S, t_frac=(w + 0.5) * W / n_rows)
            for n in ('Pelvis', 'RightFoot', 'T8'):
                if n in acc:
                    an = np.linalg.norm(acc[n][s], axis=1)
                    row[f'rms_{n}'] = float(np.sqrt(np.mean((an - an.mean()) ** 2)))
                    if n == 'Pelvis':
                        row['dom_freq_hz'], row['peak_ratio'] = dom_freq(an, fs)
            if 'grf' in keys:
                g = z['grf'][s]
                row['vgrf_p95_l'] = float(np.percentile(g[:, 2], 95)); row['vgrf_p95_r'] = float(np.percentile(g[:, 8], 95))
            wins.append(row)
    # çıktılar
    def write(path, rows):
        cols = []
        for r in rows:
            for k in r:
                if k not in cols: cols.append(k)
        with open(path, 'w') as f:
            f.write(','.join(cols) + '\n')
            for r in rows: f.write(','.join('' if r.get(c) is None else str(r.get(c)) for c in cols) + '\n')
    write(os.path.join(a.out, 'qc_subject.csv'), subj)
    write(os.path.join(a.out, 'qc_windows.csv'), [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in wins])
    trend = []
    for t in sorted({r['tag'] for r in wins}):
        rr = [r for r in wins if r['tag'] == t]
        tt = np.array([r['t_frac'] for r in rr])
        d = dict(tag=t, n_windows=len(rr))
        for c in ('dom_freq_hz', 'rms_Pelvis', 'rms_RightFoot', 'rms_T8', 'vgrf_p95_l', 'vgrf_p95_r'):
            if c in rr[0]:
                v = np.array([r.get(c, np.nan) for r in rr], float)
                d[f'rho_{c}'] = round(spearman(tt, v), 3)
                k = max(1, len(v) // 4)
                d[f'chg_{c}_last_vs_first_quarter_pct'] = round(100 * (np.nanmean(v[-k:]) / np.nanmean(v[:k]) - 1), 2)
        trend.append(d)
    write(os.path.join(a.out, 'qc_trend.csv'), trend)
    print('Bitti:', os.path.abspath(a.out), len(subj), 'dosya')


if __name__ == '__main__':
    main()
