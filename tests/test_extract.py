# artificial test: caascaded structure, 
import json, sys, os, numpy as np
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
sys.path.insert(0, SRC)
import extract_channels as E
E.CHUNK = 4000
rng = np.random.default_rng(0)
N = 500
def arr(k): return rng.normal(size=(N, k))
names = E.IMU_NAMES
d = {'FPGRFData': arr(19).tolist(), 'FPGRFDataLabel': ['time', 'a'], 'IMCData': arr(30).tolist(),
     'DeltaT': {'Motion': -410}, 'CoMData': arr(3).tolist(),
     'IMCsensor': {'sensorOrientation': {n: arr(4).tolist() for n in names},
                   'sensorFreeAcceleration': {n: arr(3).tolist() for n in names},
                   'sensorMagneticField': {n: arr(3).tolist() for n in names}},
     'IMCsegment': {'orientation': {n: arr(4).tolist() for n in names}, 'angularVelocity': {n: arr(3).tolist() for n in names},
                    'angularAcceleration': {n: arr(3).tolist() for n in names}},
     'IMCDataLabel': ['time'] + [f'j{i}' for i in range(29)]}
s = json.dumps(d, separators=(',', ':'))
open('/tmp/full.json', 'w').write(s)
ref = np.array(d['IMCsensor']['sensorFreeAcceleration']['RightFoot'], dtype=np.float32)
o, m = E.extract('/tmp/full.json')
assert np.allclose(o['acc_RightFoot'], ref, atol=1e-6), 'acc'
assert o['grf'].shape == (N, 19) and o['imc'].shape == (N, 30) and 'gyr_Pelvis' in o
assert m['deltaT_motion'] == -410 and m['labels']['imc'][0] == 'time' and not m['file_truncated']
# kesik dosya: angularAcceleration ortasında kes
cut = s.index('"angularAcceleration"') + 3000
open('/tmp/trunc.json', 'w').write(s[:cut])
o2, m2 = E.extract('/tmp/trunc.json')
assert m2['file_truncated'] and np.allclose(o2['gyr_LeftFoot'], np.array(d['IMCsegment']['angularVelocity']['LeftFoot'], dtype=np.float32), atol=1e-6)
print('TEST OK', len(o), len(o2), m2.get('partial_channels'))

# Ana akış testi: sahte klasör yapısı, atomik yazma, yarım dosya temizliği
import subprocess, shutil
root = '/tmp/fakeroot'; shutil.rmtree(root, ignore_errors=True)
os.makedirs(f'{root}/Indoor/SDI01/processed'); shutil.copy('/tmp/full.json', f'{root}/Indoor/SDI01/processed/data_SDI01_Fatigue.json')
os.makedirs('/tmp/exo', exist_ok=True); open('/tmp/exo/indoor_SDI01_Fatigue.npz', 'wb').write(b'bozuk')
r = subprocess.run([sys.executable, os.path.join(SRC, 'extract_channels.py'), '--root', root, '--out', '/tmp/exo'], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-300:])
assert os.path.exists('/tmp/exo/indoor_SDI01_Fatigue.json') and np.load('/tmp/exo/indoor_SDI01_Fatigue.npz')['grf'].shape == (500, 19)
print('main progress is OK')
