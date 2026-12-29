# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from triangle import *
def run(seeds):
    tri=positions(3); sq=positions(4)
    line=np.column_stack([np.linspace(-1,1,3),np.zeros(3)])
    vals={k:[] for k in range(1,5)}; extra={}
    for seed in seeds:
        rng=np.random.default_rng(seed)
        twist=np.array([0,2*np.pi/3,4*np.pi/3])
        th=simulate(twist,K=0.5,Kn=1.5,nucleus=np.pi,steps=800)
        vals[1].append(order(th)); extra['align_true']=float(np.mean(np.cos(th)))
        def config(z):
            caps=[2,8,18,32,32,18,8]; v=[]; rem=z
            for c in caps:
                take=min(c,rem); v.append(take); rem-=take
            return np.array(v+[z],float)
        table=np.array([config(z) for z in range(1,119)])
        correct=0
        for _ in range(200):
            z=rng.integers(0,118); noisy=table[z]+rng.normal(0,0.3,8)
            correct+=int(np.argmin(np.sum((table-noisy)**2,axis=1)))==z
        vals[2].append(correct/200)
        vals[3].append(abs(centroid_proxy(np.zeros(3),tri))-abs(centroid_proxy(np.zeros(3),line)))
        vals[4].append(abs(abs(centroid_proxy(np.zeros(3),tri))-abs(centroid_proxy(np.zeros(4),sq))))
    means={f"R{k}":float(np.mean(v)) for k,v in vals.items()}
    checks={"R1":bool(means["R1"]>=0.95 and extra['align_true']<=-0.95),
            "R2":bool(means["R2"]>=0.95),"R3":bool(means["R3"]>=0.50),
            "R4":bool(means["R4"]<=0.05)}
    return means,extra,checks
if __name__=="__main__":
    out={}
    for name,seeds in [("C",range(2026123010,2026123018)),("D",range(2026223010,2026223018))]:
        means,extra,checks=run(list(seeds)); score=sum(checks.values())
        out[name]={"score":f"{score}/4","means":means,"extra":extra,"checks":checks}
        print(name,score,"/4",{k:round(v,4) for k,v in means.items()},extra,checks)
    json.dump(out,open("results_v2.json","w"),indent=2)
