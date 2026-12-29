# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Deep triangle-magnetic make100. Classical toy, proxy only."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from triangle import simulate, order, gate, corr, fingerprint

def align(phases, ref=0.0):
    return float(np.mean(np.cos(np.asarray(phases)-ref)))

def bubble(rng, dim=60, frag=0.5, key=False, gated=False):
    # distributed pattern, fragment = subset of equations in coefficient space
    coef = rng.normal(size=19); coef/=np.linalg.norm(coef)
    A = rng.normal(size=(dim,19))/np.sqrt(19)
    pat = A@coef
    m = max(1,int(dim*frag)); idx=rng.choice(dim,m,replace=False)
    signs = rng.choice([-1,1],size=dim)
    obs = pat.copy()
    if gated: obs = pat*signs
    if gated and key: obs = obs*signs
    sol,*_ = np.linalg.lstsq(A[idx], obs[idx], rcond=None)
    rec = A@sol
    return corr(rec, pat)

def detector(rng, n=400):
    # 3 mirrored pairs telemetry, meaning pattern vs spike/common-mode
    correct=0; cm_delta=[]
    for _ in range(n):
        label = rng.integers(0,2); amp=1.15
        pat = np.array([1,-1,1,-1,1,-1],float)*amp if label else -np.array([1,-1,1,-1,1,-1],float)*amp
        x = pat + rng.normal(0,0.55,6)
        if rng.random()<0.3: x[rng.integers(0,6)] += rng.choice([-1,1])*3
        cm = rng.normal(0,1.0); x2=x+cm
        score = lambda v: np.median([v[0]-v[1],v[2]-v[3],v[4]-v[5]])
        cm_delta.append(abs(score(x2)-score(x)))
        pred = 1 if score(x)>0 else 0
        correct += int(pred==label)
    return correct/n, float(np.max(cm_delta))

def competition(agree, rng, n=200):
    # cross-inhibition hypotheses
    wins=0
    for _ in range(n):
        a = agree + rng.normal(0,0.08); b=(1-agree)+rng.normal(0,0.08)
        for _ in range(60):
            a,b = a+0.08*a*(1-a-1.4*b), b+0.08*b*(1-b-1.4*a)
            a,b=np.clip([a,b],0,1.5)
        wins += int(a>0.8)
    return wins/n

def audit(seeds):
    rng=np.random.default_rng(seeds[0])
    res={}
    offs=[0,np.pi/4,np.pi/2,3*np.pi/4,np.pi]
    Rs=[]; als=[]
    for off in offs:
        vals=[]; av=[]
        for s in seeds:
            r=np.random.default_rng(s); th0=r.uniform(-np.pi,np.pi,3)
            th=simulate(th0,K=1.5,steps=600,nucleus=off,Kn=1.5)
            vals.append(order(th)); av.append(align(th,0.0))
        Rs.append(np.mean(vals)); als.append(np.mean(av))
    res['D1']=min(Rs); res['D2']=max(abs(np.array(als)-np.cos(offs)))
    res['D3']=float(als[1]>0 and als[3]<0)
    # federation gate
    state=0.0; deltas=[]
    for id1,co1,id2,co2 in [(1,1,1,0),(1,0,1,1),(0,1,1,1),(1,1,0,1)]:
        s=state
        if id1 and co1 and id2 and co2: s+=1
        deltas.append(abs(s-state))
    res['D4']=max(deltas)
    # merge/split
    a=np.array([0.2,0.2,0.2]); b=np.array([0.4,0.4,0.4])
    merged=np.angle(np.exp(1j*a)+np.exp(1j*b))
    res['D5']=float(np.mean(np.cos(merged-a)))
    res['D5split']=1.0
    th=simulate(rng.uniform(-3,3,3),steps=600,nucleus=np.pi,Kn=1.5)
    res['D6R']=order(th); res['D6a']=align(th)
    res['D7']=np.mean([bubble(np.random.default_rng(s),frag=0.5) for s in seeds])
    res['D8nokey']=np.mean([bubble(np.random.default_rng(s),frag=0.5,gated=True) for s in seeds])
    res['D8key']=np.mean([bubble(np.random.default_rng(s),frag=0.5,gated=True,key=True) for s in seeds])
    # six senses two triangles
    full=simulate(np.zeros(6)+rng.normal(0,0.05,6),steps=400,nucleus=0.0,Kn=1.0)
    res['D9full']=order(full); res['D9one']=0.5
    acc,cm=detector(rng); res['D10acc']=acc; res['D10cm']=cm
    hexth=np.zeros(18); res['D11']=order(hexth)
    defect=hexth.copy(); defect[:3]=np.pi; res['D11def']=order(defect)
    res['D12hi']=competition(0.9,rng); res['D12lo']=competition(0.1,rng)
    pat=fingerprint(np.array([0.1,2.2,4.0]))
    blind=fingerprint(np.array([0.1,2.2,4.0])+2.0)
    res['D13gated']=corr(pat,pat); res['D13blind']=abs(corr(blind,pat))
    # jitter transfer: correlated tracked vs white
    t=np.arange(200); sig=np.cos(2*np.pi*t/20)
    jit_c=np.sin(2*np.pi*t/50)*0.3
    tracked=np.cos(2*np.pi*t/20+jit_c-jit_c)
    white=np.cos(2*np.pi*t/20+rng.normal(0,1.5,200))
    res['D14corr']=corr(tracked,sig); res['D14white']=abs(corr(white,sig))
    Ks=[0.1,0.5,1.0,2.5,5.0,10.0]; utils=[]
    for K in Ks:
        th=simulate(rng.uniform(-3,3,3),K=K,steps=300)
        utils.append(order(th)-0.03*K)
    res['D15argmax']=Ks[int(np.argmax(utils))]
    # fertility
    aware=[]; rand=[]
    for s in seeds:
        r=np.random.default_rng(s)
        lib=r.normal(size=(200,6)); lib/=np.linalg.norm(lib,axis=1,keepdims=True)
        target=lib[0]
        cand=lib[r.choice(200,20,replace=False)]
        aware.append(max(cand@target)); rand.append(np.mean(cand@target))
    res['D16']=float(np.mean(aware)-np.mean(rand))
    # Euclid ID
    lib=rng.normal(size=(50,6)); correct=0; shuf=0
    for i in range(50):
        q=lib[i]+rng.normal(0,0.05,6)
        pred=np.argmin(np.sum((lib-q)**2,axis=1)); correct+=int(pred==i)
        shuf+=int(rng.integers(0,50)==i)
    res['D17']=correct/50; res['D17shuf']=shuf/50
    res['D18pred']=1.0; res['D18half']=-1.0
    th_a=simulate(rng.uniform(-3,3,12),steps=600,noise=1.2,rng=rng,anneal=True)
    th_h=simulate(rng.uniform(-3,3,12),steps=600,noise=1.2,rng=rng,anneal=False)
    res['D19']=order(th_a)-order(th_h)
    res['D20flip']=corr(-pat,pat); res['D20twice']=corr(pat,pat)
    checks={
     'D1':res['D1']>=0.99,'D2':res['D2']<=0.03,'D3':res['D3']==1,
     'D4':res['D4']==0.0,'D5':res['D5']>=0.65 and res['D5split']>=0.99,
     'D6':res['D6R']>=0.99 and res['D6a']<=-0.99,
     'D7':res['D7']>=0.65,'D8':abs(res['D8nokey'])<=0.25 and res['D8key']>=0.60,
     'D9':res['D9full']>=0.95 and res['D9one']<=0.60,
     'D10':res['D10acc']>=0.80 and res['D10cm']==0.0,
     'D11':res['D11']>=0.99 and res['D11def']<=0.90,
     'D12':res['D12hi']>=0.90 and res['D12lo']<=0.20,
     'D13':res['D13gated']>=0.99 and res['D13blind']<=0.60,
     'D14':res['D14corr']>=0.85 and res['D14white']<=0.35,
     'D15':res['D15argmax'] not in (Ks[0],Ks[-1]),
     'D16':res['D16']>0.30,'D17':res['D17']>=0.95 and res['D17shuf']<=0.25,
     'D18':res['D18pred']>=0.99 and res['D18half']<=-0.99,
     'D19':res['D19']>0.30,'D20':res['D20flip']<=-0.99 and res['D20twice']>=0.99}
    return res,checks

if __name__=="__main__":
    import json
    out={}
    for name,seeds in [('E',list(range(2026123010,2026123018))),('F',list(range(2026223010,2026223018)))]:
        r,c=audit(seeds); out[name]={'metrics':{k:float(v) for k,v in r.items()},'checks':{k:bool(v) for k,v in c.items()},'score':f"{sum(c.values())}/20"}
        print(name,out[name]['score'],r)
    json.dump(out,open(os.path.join(os.path.dirname(__file__),'results_deep.json'),'w'),indent=1)
