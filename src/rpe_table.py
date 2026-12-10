import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import *
import openpyxl, json, pandas as pd, datetime
wb=openpyxl.load_workbook(os.path.join(DATA,'BorgScales_fatigue.xlsx'),data_only=True); ws=wb.active
rows=list(ws.iter_rows(values_only=True))
dur=pd.read_csv(os.path.join(QC,'qc_subject.csv')).set_index('tag').dur_s
env=None; out=[]
for r in rows:
    if r[1]=='OUTDOOR': env='outdoor'; continue
    if r[0] is None: continue
    if env is None: env='indoor'
    vals=[v for v in r[1:-1]]  # start, 0:00, 1:30...
    s=f'SDI{int(r[0]):02d}'
    seq=[v for v in vals if v is not None]
    end=r[-1]
    out.append(dict(env=env,sub=s,n=len(seq),start=vals[0],seq=seq,last=seq[-1] if seq else None,mx=max(seq) if seq else None,
                    dur=dur.get(f'{env}_{s}_Fatigue')))
d=pd.DataFrame(out)
d['n_x90']=d.n*90
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',80)
print(d[d.n>0][['env','sub','n','start','last','mx','dur','n_x90','seq']].to_string())
d.to_csv(os.path.join(WORK,'v2_rpe_table.csv'),index=False)
