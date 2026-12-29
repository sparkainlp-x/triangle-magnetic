# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, os
from trideep import bubble, detector
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
from triangle import simulate, order, corr
out={}
for name,seeds in [('G',list(range(2026123110,2026123118))),('H',list(range(2026223110,2026223118)))]:
    rng=np.random.default_rng(seeds[0])
    acc,cm=detector(rng)
    t=np.arange(200); sig=np.cos(2*np.pi*t/20)
    white=abs(corr(np.cos(2*np.pi*t/20+rng.normal(0,2.0,200)),sig))
    diffs=[]
    for s in seeds:
        r=np.random.default_rng(s); th0=r.uniform(-3,3,12)
        a=simulate(th0,steps=1500,noise=1.2,rng=np.random.default_rng(s+1),anneal=True)
        h=simulate(th0,steps=1500,noise=1.2,rng=np.random.default_rng(s+1),anneal=False)
        diffs.append(order(a)-order(h))
    nokey=np.mean([bubble(np.random.default_rng(s),dim=120,frag=0.5,gated=True) for s in seeds])
    key=np.mean([bubble(np.random.default_rng(s),dim=120,frag=0.5,gated=True,key=True) for s in seeds])
    checks={'R1':bool(cm<=1e-12),'R2':bool(white<=0.35),'R3':bool(np.mean(diffs)>0.30),'R4':bool(abs(nokey)<=0.25 and key>=0.60)}
    out[name]={'cm':float(cm),'white':float(white),'anneal_diff':float(np.mean(diffs)),'nokey':float(nokey),'key':float(key),'checks':checks,'score':f"{sum(checks.values())}/4"}
    print(name,out[name])
json.dump(out,open(os.path.join(os.path.dirname(__file__),'results_deep_v2.json'),'w'),indent=1)
