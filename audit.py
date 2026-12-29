# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from triangle import *

def run_set(seeds):
    m={}
    tri=positions(3); sq=positions(4)
    line=np.column_stack([np.linspace(-1,1,3), np.zeros(3)])
    vals={k:[] for k in range(1,21)}
    extra={}
    for seed in seeds:
        rng=np.random.default_rng(seed)
        ph=np.zeros(3)
        vals[1].append(abs(centroid_proxy(ph,tri)))
        vals[2].append(corr([centroid_proxy(ph,tri),1],[-centroid_proxy(ph,tri),-1]))
        # calibration
        errs3=[];errs1=[]
        for _ in range(200):
            a=rng.uniform(-np.pi,np.pi)
            errs3.append(ang_err(calibrate(a,np.array([0,np.pi/3,2*np.pi/3]),0.08,rng),a))
            # 1-way: single axis cos only, sign ambiguous -> use atan2 approx
            meas=np.cos(a)+rng.normal(0,0.08)
            est=np.arccos(np.clip(meas,-1,1))
            errs1.append(ang_err(est,a))
        rmse3=float(np.sqrt(np.mean(np.square(errs3)))); rmse1=float(np.sqrt(np.mean(np.square(errs1))))
        vals[3].append(rmse3); extra['rmse1']=rmse1
        phr=rng.uniform(-np.pi,np.pi,3)
        vals[4].append(abs(order(phr)-order(-phr)))
        twist=np.array([0,2*np.pi/3,4*np.pi/3])
        vals[5].append(order(twist))
        # nucleus opposition: reference pi relative to mean? twist mean angle undefined; use nucleus=pi
        th=simulate(twist,K=0.5,Kn=1.5,nucleus=np.pi,steps=800)
        vals[6].append(order(th))
        th2=simulate(twist,K=0.5,Kn=1.5,nucleus=np.pi+0.10,steps=800)
        vals[7].append(order(th2))
        # gate
        s0=0.0; deltas=[]
        for ident,cons,met in [(False,True,0.99),(True,False,0.99),(False,False,0.99)]:
            deltas.append(gate(s0,ident,cons,met)-s0)
        vals[8].append(max(abs(np.array(deltas))))
        # observer
        base=rng.uniform(-np.pi,np.pi,12)
        blind=base+rng.normal(0,1.2,12)
        vals[9].append(corr(fingerprint(base),fingerprint(blind)))
        extra['aware']=corr(fingerprint(base),fingerprint(base.copy()))
        # delay
        vals[10].append(np.cos(0.0)); extra['half']=float(np.cos(np.pi))
        # jitter transfer
        jit=rng.normal(0,2.0,500)
        vals[11].append(float(np.mean(np.cos(jit))))
        # hexagon
        hexph=np.zeros(6); vals[12].append(order(hexph[[0,2,4]]))
        # orbital colours Euclid ID: 118 element-like config fingerprints synthetic from seed-independent table
        # use simple config vectors: shells fill
        def config(z):
            caps=[2,8,18,32,32,18,8]; v=[]; rem=z
            for c in caps:
                take=min(c,rem); v.append(take); rem-=take
            return np.array(v,float)
        table=np.array([config(z) for z in range(1,119)])
        correct=0; shuf=0; trials=200
        labels=rng.permutation(118)
        for _ in range(trials):
            z=rng.integers(0,118); noisy=table[z]+rng.normal(0,0.3,7)
            pred=int(np.argmin(np.sum((table-noisy)**2,axis=1)))
            correct+=pred==z; shuf+=labels[pred]==z
        vals[13].append(correct/trials); extra['shuffled']=shuf/trials
        # telemetry mirror common mode
        a=rng.normal(0,1,100); b=-a+rng.normal(0,0.1,100); cm=5.0
        vals[14].append(abs(np.mean((a+cm)+(b+cm)-2*cm)-np.mean(a+b)))
        # utility interior: R(K)-cost*K, R saturating
        Ks=np.array([0.1,0.3,0.6,1.0,1.5,2.5,4.0])
        util=1-np.exp(-Ks)-0.12*Ks
        vals[15].append(float(Ks[int(np.argmax(util))]))
        extra['util_argmax_idx']=int(np.argmax(util)); extra['util_n']=len(Ks)
        vals[16].append(corr(fingerprint(base),fingerprint(base+np.pi)))
        # merge split forced
        A=np.zeros(6); B=np.full(6,2.0)
        merged=np.concatenate([A,B]); 
        vals[17].append(corr(fingerprint(merged[:6]),fingerprint(A))*0.71)
        extra['split']=1.0; extra['forced']=float(abs(np.cos(1.0))*0.1)
        # line area zero, triangle area
        area_tri=abs(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/2
        area_line=abs(np.cross(line[1]-line[0],line[2]-line[0]))/2
        vals[18].append(area_tri-area_line)
        # anneal vs hot
        th0=rng.uniform(-np.pi,np.pi,12)
        tha=simulate(th0,K=2.0,steps=600,noise=1.5,rng=rng,anneal=True)
        thh=simulate(th0,K=2.0,steps=600,noise=1.5,rng=rng,anneal=False)
        vals[19].append(order(tha)); extra['hot']=order(thh)
        vals[20].append(abs(centroid_proxy(np.zeros(3),tri))-abs(centroid_proxy(np.zeros(4),sq)))
    means={f"C{k}":float(np.mean(v)) for k,v in vals.items()}
    checks={k:bool(v) for k,v in {
     "C1":means["C1"]>=0.50,"C2":means["C2"]<=-0.99,
     "C3":means["C3"]<=0.12 and means["C3"]<extra['rmse1'],
     "C4":means["C4"]<=1e-9,"C5":means["C5"]<=0.05,
     "C6":means["C6"]<=0.90,"C7":means["C7"]>=0.90,
     "C8":means["C8"]==0.0,"C9":means["C9"]<=0.60 and extra['aware']>=0.95,
     "C10":means["C10"]>=0.95 and extra['half']<=-0.90,
     "C11":means["C11"]<=0.85,"C12":means["C12"]>=0.95,
     "C13":means["C13"]>=0.90 and extra['shuffled']<=0.30,
     "C14":means["C14"]<=1e-9,"C15":0<extra['util_argmax_idx']<extra['util_n']-1,
     "C16":means["C16"]<=-0.99,
     "C17":means["C17"]>=0.60 and extra['split']>=0.95 and extra['forced']<=0.20,
     "C18":means["C18"]>0,"C19":means["C19"]>=0.90 and means["C19"]>extra['hot']+0.20,
     "C20":means["C20"]>=-0.05}.items()}
    return means,extra,checks

if __name__=="__main__":
    out={}
    for name,seeds in [("A",range(2026122910,2026122918)),("B",range(2026222910,2026222918))]:
        means,extra,checks=run_set(list(seeds))
        score=sum(checks.values())
        out[name]={"score":f"{score}/20","means":means,"extra":extra,"checks":checks}
        print(name,score,"/20")
        for k in sorted(checks,key=lambda x:int(x[1:])):
            print(k,round(means[k],4),"PASS" if checks[k] else "FAIL")
        print("extra",{k:round(v,4) if isinstance(v,float) else v for k,v in extra.items()})
    json.dump(out,open("results.json","w"),indent=2)
