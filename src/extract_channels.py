#!/usr/bin/env python3
"""Extracts only the required channels from the JSON files (big ones)

Files is not loaded into memory. only scanned with mmap command, all blocks are converted as numbers
Çıktı: <out>/<env>_<SDIxx>_<kosul>.npz (float32) + .json (high level info)
Repeatable: existing npz is assigned.

Kullanım:
    python extract_channels.py                       # asks for path, all samples, only Fatigue
    python extract_channels.py --root "/yol" --subjects SDI01 SDI04 --conditions Fatigue 13kph
    python extract_channels.py --root "/yol" --env Indoor --out ./extracted
Finally extracted_summary.csv is created. To be checked: all files in extracted folder
"""
import argparse, csv, json, mmap, os, re, shutil, sys, time
import numpy as np

KEY = re.compile(rb'"([A-Za-z][A-Za-z0-9_]*)":')
CHUNK = 48 * 1024 * 1024


TOP_DICTS = {'IMCsensor', 'IMCsegment'}
SUB_DICTS = {'sensorOrientation', 'sensorFreeAcceleration', 'sensorMagneticField',
             'orientation', 'angularVelocity', 'angularAcceleration', 'position', 'velocity', 'acceleration'}
TOP_ARRAYS = {'FPGRFData', 'IKAngData', 'IMCData', 'CoMData'}
IMU_NAMES = ['Pelvis', 'T8', 'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot']

# required channels: (path) -> output name
WANT = {('IMCsensor', 'sensorOrientation', n): f'ori_{n}' for n in IMU_NAMES}
WANT.update({('IMCsensor', 'sensorFreeAcceleration', n): f'acc_{n}' for n in IMU_NAMES})
WANT.update({('IMCsegment', 'angularVelocity', n): f'gyr_{n}' for n in IMU_NAMES})
WANT.update({('FPGRFData',): 'grf', ('IKAngData',): 'ik', ('IMCData',): 'imc'})
LABELS = {'FPGRFDataLabel': 'grf', 'IKAngDataLabel': 'ik', 'IMCDataLabel': 'imc'}


def parse_block(mm, a, b, truncated):
    pos = mm.find(b'[[', a, b)
    if pos < 0:
        return None, 0
    end_pat = mm.rfind(b']]', pos, b)
    if end_pat < 0 or truncated:
        last = mm.rfind(b'],[', pos, b)          # kesik blokta son tam satır
        data_end = last + 1 if last > 0 else -1
    else:
        data_end = end_pat + 2
    if data_end <= pos:
        return None, 0
    first_close = mm.find(b']', pos, data_end)
    k = mm[pos:first_close].count(b',') + 1
    parts = []
    while pos < data_end:
        ce = min(data_end, pos + CHUNK)
        if ce < data_end:
            cut = mm.rfind(b'],[', pos, ce)
            chunk = mm[pos:cut + 1]
            pos = cut + 2
        else:
            chunk = mm[pos:data_end]
            pos = data_end
        flat = np.fromstring(chunk.translate(None, b'[]'), sep=',', dtype=np.float64)
        parts.append(flat.reshape(-1, k).astype(np.float32))
    return np.concatenate(parts, axis=0), k


def extract(path):
    size = os.path.getsize(path)
    out, labels, meta = {}, {}, {'file': path, 'size_bytes': size}
    with open(path, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        truncated_file = not mm[-8:].strip().endswith(b'}')
        meta['file_truncated'] = bool(truncated_file)
        hits = [(m.start(), m.group(1).decode()) for m in KEY.finditer(mm)]
        top = sub = None
        for i, (off, name) in enumerate(hits):
            end = hits[i + 1][0] if i + 1 < len(hits) else size
            body = off + len(name) + 3
            if name in TOP_DICTS:
                top, sub = name, None
                continue
            if top and name in SUB_DICTS and mm[body:body + 1] == b'{':
                sub = name
                continue
            if name in TOP_ARRAYS:
                top, sub = None, None
                path_key = (name,)
            elif top and sub:
                path_key = (top, sub, name)
            else:
                path_key = None
            if name in LABELS:
                m = re.match(rb'\[([^\]]*)\]', mm[body:body + 4000])
                if m:
                    labels[LABELS[name]] = json.loads('[' + m.group(1).decode() + ']')
                continue
            if name == 'Motion':
                m = re.match(rb'(-?\d+)', mm[body:body + 20])
                if m:
                    meta['deltaT_motion'] = int(m.group(1))
                continue
            if path_key in WANT:
                is_last = (i + 1 == len(hits)) and truncated_file
                arr, k = parse_block(mm, body, end, is_last)
                if arr is not None:
                    out[WANT[path_key]] = arr
                    if is_last:
                        meta.setdefault('partial_channels', []).append(WANT[path_key])
        mm.close()
    meta['labels'] = labels
    meta['rows'] = {k: int(v.shape[0]) for k, v in out.items()}
    return out, meta


def hr_from_garmin(xlsx):
    import pandas as pd  # pip install pandas openpyxl
    d = pd.read_excel(xlsx)
    cols = {'ns1:Time': 'time_utc', 'ns1:Value4': 'hr_bpm', 'ns2:Speed': 'speed_ms',
            'ns2:RunCadence': 'cadence', 'ns1:DistanceMeters3': 'dist_m'}
    keep = [c for c in cols if c in d.columns]
    d = d[keep].rename(columns=cols).dropna(subset=['time_utc'])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None)
    ap.add_argument('--env', nargs='*', default=['Indoor', 'Outdoor'])
    ap.add_argument('--subjects', nargs='*', default=None)
    ap.add_argument('--conditions', nargs='*', default=['Fatigue'])
    ap.add_argument('--out', default='./extracted')
    a = ap.parse_args()
    if not a.root:
        a.root = input('the folder path for indoor ve outdoor folders: ').strip().strip('\'"').replace('\\ ', ' ')
    os.makedirs(a.out, exist_ok=True)
    rows = []
    try:
        import pandas, openpyxl  # noqa
        garmin_ok = True
    except ImportError:
        garmin_ok = False
        print('warning: pandas/openpyxl is missing, Garmin HR will be assigned. to install: pip install pandas openpyxl')
    # clear the previous files remained from the previous session, if any (if there is no json, npz file will be invalid)
    for fn in os.listdir(a.out):
        base = os.path.join(a.out, fn)
        if fn.endswith('.tmp.npz') or (fn.endswith('.npz') and not os.path.exists(base[:-4] + '.json')):
            os.remove(base)
            print('yarim dosya silindi:', fn)
    for env in sorted(os.listdir(a.root)):
        if env.lower() not in [e.lower() for e in a.env]:
            continue
        envdir = os.path.join(a.root, env)
        for sub in sorted(os.listdir(envdir)):
            if not sub.startswith('SDI') or (a.subjects and sub not in a.subjects):
                continue
            # Garmin HR (küçük, her zaman)
            for dp, dn, fn in os.walk(os.path.join(envdir, sub, 'raw', 'Garmin') if garmin_ok else os.devnull):
                for n in fn:
                    if n == 'Fatigue.xlsx':
                        try:
                            hr_from_garmin(os.path.join(dp, n)).to_csv(
                                os.path.join(a.out, f'{env.lower()}_{sub}_garmin_Fatigue.csv'), index=False)
                        except Exception as e:
                            print('Garmin hatasi', sub, e)
            for cond in a.conditions:
                jp = os.path.join(envdir, sub, 'processed', f'data_{sub}_{cond}.json')
                tag = f'{env.lower()}_{sub}_{cond}'
                npz = os.path.join(a.out, tag + '.npz')
                if not os.path.exists(jp):
                    rows.append([env, sub, cond, 'no files', '', '', '']); continue
                if os.path.exists(npz) and os.path.exists(os.path.join(a.out, tag + '.json')):
                    print('assigned (var):', tag); continue
                t0 = time.time()
                print('processing:', tag, f'{os.path.getsize(jp)/1e6:.0f} MB', flush=True)
                try:
                    data, meta = extract(jp)
                    need = sum(v.nbytes for v in data.values())
                    free = shutil.disk_usage(a.out).free
                    if free < need * 1.2:
                        sys.exit(f'stopped: disk full. required space is {need/1e9:.2f} GB, empty space is {free/1e9:.2f} GB. '
                                 f'rerun after create a folder has enough empty space with --out command .')
                    tmp = os.path.join(a.out, tag + '.tmp.npz')
                    np.savez_compressed(tmp, **data)
                    os.replace(tmp, npz)
                    meta['npz_mb'] = round(os.path.getsize(npz) / 1e6, 1)
                    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
                        json.dump(meta, f)
                    n = max(meta['rows'].values()) if meta['rows'] else 0
                    rows.append([env, sub, cond, 'tamam', n, int(meta['file_truncated']), len(data)])
                    print(f'  OK {time.time()-t0:.0f} s, kanal={len(data)}, satir={n}, kesik={meta["file_truncated"]}, npz={meta["npz_mb"]} MB', flush=True)
                except OSError as e:
                    for t in (os.path.join(a.out, tag + '.tmp.npz'),):
                        if os.path.exists(t):
                            os.remove(t)
                    sys.exit(f'Stopped ({e!r}). Disk might be full, show an another folder with --out command.')
                except Exception as e:
                    rows.append([env, sub, cond, f'HATA {e!r}', '', '', ''])
                    print('  Error', repr(e), flush=True)
                with open(os.path.join(a.out, 'extracted_summary.csv'), 'w', newline='') as f:
                    csv.writer(f).writerows([['env', 'subject', 'condition', 'durum', 'satir', 'kesik', 'kanal_sayisi']] + rows)
    print('Finished. Output folder:', os.path.abspath(a.out))


if __name__ == '__main__':
    main()
