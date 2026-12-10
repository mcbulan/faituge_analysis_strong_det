import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import *
import pandas as pd, numpy as np
def meta(f):
    d=pd.read_csv(f,sep=';',header=None,dtype=str).fillna('')
    hdr=d.iloc[3].tolist(); cols=hdr[4:]
    rows={r[0]:r[4:] for r in d.values.tolist() if r[0]}
    out=pd.DataFrame({k:rows[k] for k in ['SubjectID','Age','Sex','Weight','RunningExp','RaceTime','TrialIDs','EMG','ForcePlate','OpticalMoCap','HeartRate']})
    return out
I=meta(os.path.join(DATA,'metadataSubjectsIndoor.csv')); O=meta(os.path.join(DATA,'metadataSubjectsOutdoor.csv'))
I=I[I.SubjectID!=''];O=O[O.SubjectID!='']
print(I.to_string());print(O.to_string())
def borg(sheet_rows):
    pass
b=pd.read_excel(os.path.join(DATA,'BorgScales_fatigue.xlsx'),header=None)
def blocks(r0,r1):
    res={}
    for i in range(r0,r1):
        sid=b.iloc[i,0]
        if pd.isna(sid): continue
        v=b.iloc[i,1:].dropna().tolist()
        v=[x for x in v if isinstance(x,(int,float))]
        res[int(sid)]=v
    return res
bi=blocks(1,17); 
oi=[i for i in range(len(b)) if b.iloc[i,1]=='OUTDOOR'][0]
bo=blocks(oi+1,len(b))
print('indoor RPE',{k:(len(v),v[-1] if v else None) for k,v in bi.items()})
print('outdoor RPE',{k:(len(v),v[-1] if v else None) for k,v in bo.items()})

# Summary table: accessbility based on each runner
fat_in={1,3,4,6,7,9,11,14,15,16}   # README: indoor Fatigue = y
fat_out={1,2,3,4,5,6,7,8,9,10,12,14,15}  # README: outdoor Fatigue = y
rows=[]
for s in range(1,17):
    rows.append(dict(subject=f'SDI{s:02d}',indoor_fatigue_file=s in fat_in,indoor_rpe_n=len(bi.get(s,[])),
        outdoor_fatigue_file=s in fat_out,outdoor_rpe_n=len(bo.get(s,[])),
        indoor_usable=(s in fat_in and len(bi.get(s,[]))>0),
        outdoor_usable=(s in fat_out and len(bo.get(s,[]))>0)))
t=pd.DataFrame(rows); t['paired']=t.indoor_usable&t.outdoor_usable
t.to_csv(os.path.join(WORK,'v2_subject_inventory.csv'),index=False)
print(t.to_string()); print(t[['indoor_usable','outdoor_usable','paired']].sum())
