"""compare.py SWIFT_RUNS OUT_OF_BUCKEYE...: the errors of every word, engine against engine."""
import json,sys
from pathlib import Path
import numpy as np
runs=Path(sys.argv[1]); names=[Path(p).name for p in sys.argv[2:]]; E={n:[] for n in ['swift',*names]}; silence=[]; before=[]
for f in sorted(runs.iterdir()):
    truth=json.loads((f/'truth.json').read_text()); found=[tuple(map(float,l.split('\t'))) for l in (f/'swift.tsv').read_text().splitlines()]
    for t in truth:
        parts=[w for w in found if t['location']<=w[0]<t['location']+t['length']]
        E['swift'].append((parts[0][1]-t['time'],parts[-1][2]-t['end']) if parts else (np.nan,np.nan))
    for p in sys.argv[2:]:
        rows=[l.split('\t') for l in (Path(p)/f'{f.name}.tsv').read_text().splitlines()]; assert len(rows)==len(truth)
        E[Path(p).name]+=[(np.nan,np.nan) if r[2]=='-' else (float(r[2]),float(r[3])) for r in rows]
    silence+=[t['pause'] for t in truth[1:]]+[0.]; before+=[t['pause'] for t in truth]
E={n:np.array(v) for n,v in E.items()}; silence,before=np.array(silence),np.array(before); print(len(silence),'words')
for title,column,mask in (('start',0,silence>-1),('start after a pause',0,before>.4),('end',1,silence<=.4),('end before a pause',1,silence>.4)):
    print(title,mask.sum())
    for n,e in E.items():
        x=e[mask,column]; lost=np.isnan(x); y=abs(x); d=abs(x-np.nanmedian(x))
        print(f"  {n:9} shift {1000*np.nanmedian(x):+5.0f} ms, median error {1000*np.nanmedian(y):3.0f} |"+' '.join(f">{int(1000*t)} {100*(lost|(y>t)).mean():5.2f}%" for t in (.05,.1,.2,.5))+f" | shift out: >100 {100*(lost|(d>.1)).mean():5.2f}% >200 {100*(lost|(d>.2)).mean():5.2f}% | lost {100*lost.mean():.2f}%")
bad={n:np.isnan(e[:,0])|(abs(e[:,0])>.5) for n,e in E.items()}
for a,b in (('swift',n) for n in names): print(f"{a} and {b}, starts over 0.5 s or lost: both right {(~bad[a]&~bad[b]).sum()}, only {b} right {(bad[a]&~bad[b]).sum()}, only {a} right {(~bad[a]&bad[b]).sum()}, both wrong {(bad[a]&bad[b]).sum()}")
