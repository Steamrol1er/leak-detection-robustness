"""Night rules on the small leaks against the same scenarios with the leak taken out (five splits, no training).

Both rules read only the inlet meter, so a leak-free twin is the inlet flow minus the leak's flow (orifice equation, Cd 0.75).
Intervals resample splits and scenarios (2,000 draws). Run: python scripts/small_leak_twins.py
"""
import copy
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = ["src", "scripts"]
import data, round12 as R12, rule_baseline as RB
from metrics import event_metrics
hit=lambda p,e,o: event_metrics([(p,e,o,2)],0.0,3,0.5)["event_recall"]
rng=np.random.default_rng(0)
for rule in ("weekday_night","night_flow"):
    rr,tt,mx=[],[],[]
    for k in range(5):
        cfg,parts,norm,groups,_=R12.setup(k)
        ends=np.load(f"results_r6/robust_split_{k}.npz",allow_pickle=True)["ends"]
        S=data.load_scenarios(cfg,"data/scenarios_small")
        fn,thr=RB.fit_rule(cfg,norm,groups,rule,parts["val"])
        r,t=[],[]
        for s in S:
            if s.onset is None: continue
            L=s.meta["leak"]; p=np.load(f"data/scenarios_small/scenario_{s.index:04d}.npz")["pressure"][:,s.meta["nodes"].index(L["node"])]
            n=np.arange(len(p)); w=L["peak_step"]-L["onset_step"]
            a=L["area_m2"]*np.where(n<s.onset,0,np.clip((n-s.onset)/w,0,1) if w else 1)
            q=0.75*a*np.sqrt(2*9.81*p)*3600; mx.append(q.max())
            c=copy.copy(s); c.flow=s.flow.copy(); c.flow[:,0]-=q
            go=lambda z:(lambda v:hit(fn(z,v,np.ones_like(v))[0]-thr,ends,int(s.onset)))(norm.scenario(z))
            r.append(go(s)); t.append(go(c))
        rr.append(r); tt.append(t)
    r,t=np.array(rr,float),np.array(tt,float); d=r-t; nl=d.shape[1]
    b=[d[rng.integers(5,size=5)][:,rng.integers(nl,size=nl)].mean() for _ in range(2000)]
    print(rule,nl,'peak leak m3/h',round(min(mx),1),round(max(mx),1),'recall',r.mean().round(3),'twin',t.mean().round(3),'diff',d.mean().round(3),np.percentile(b,[2.5,97.5]).round(3),'by split',t.mean(1).round(2))
