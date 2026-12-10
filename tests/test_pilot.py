import numpy as np, os, shutil
IMUS = ['Pelvis','T8','RightUpperLeg','RightLowerLeg','RightFoot','LeftUpperLeg','LeftLowerLeg','LeftFoot']
d='/tmp/synth_v2'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d)
rng=np.random.default_rng(1)
for env,fs,subs in (('outdoor',240,range(1,7)),('indoor',128,range(1,5))):
    for s in subs:
        n=int(500*fs); t=np.arange(n)/fs; frac=t/t[-1]
        f0=2.6+0.2*frac+0.05*rng.normal()
        data={}
        for k,name in enumerate(IMUS):
            amp=(1+0.4*frac)*(1+0.3*k)
            a=np.stack([amp*np.sin(2*np.pi*f0*t+k)+0.3*rng.normal(size=n) for _ in range(3)],1)
            ang=np.cumsum(0.002*rng.normal(size=(n,3)),0)*0+0.3*np.sin(2*np.pi*f0/2*t)[:,None]*np.array([1,0.2,0.1])*(1+0.2*frac)[:,None]
            q=np.concatenate([np.ones((n,1)),ang/2],1); q/=np.linalg.norm(q,axis=1,keepdims=True)
            data[f'acc_{name}']=a.astype(np.float32); data[f'ori_{name}']=q.astype(np.float32)
        np.savez_compressed(f'{d}/{env}_SDI{s:02d}_Fatigue.npz',**data)
