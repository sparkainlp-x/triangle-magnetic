# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Magnetic triangle classical toy. Magnetic = circulation proxy only."""
import numpy as np

def positions(n, radius=1.0):
    a = np.arange(n) * 2*np.pi/n + np.pi/2
    return np.column_stack([radius*np.cos(a), radius*np.sin(a)])

def centroid_proxy(phases, pos):
    # Biot-Savart-like: tangential current at each node, field proxy at centroid
    # current direction tangent, magnitude cos(phase); z-component proxy
    tang = np.column_stack([-pos[:,1], pos[:,0]])
    norms=np.linalg.norm(tang,axis=1,keepdims=True)
    tang=np.where(norms>1e-12, tang/np.maximum(norms,1e-12), np.array([1.0,0.0]))  # centre-node fallback, disclosed
    cur = np.cos(phases)[:,None] * tang
    r = -pos
    dist = np.linalg.norm(r, axis=1)
    bz = np.sum((cur[:,0]*r[:,1] - cur[:,1]*r[:,0]) / (dist**3 + 1e-12))
    return float(bz / len(phases))

def order(phases):
    return float(abs(np.mean(np.exp(1j*np.asarray(phases)))))

def simulate(phases0, K=1.5, steps=800, dt=0.05, nucleus=None, Kn=1.5,
             noise=0.0, rng=None, anneal=False):
    th = np.array(phases0, dtype=float)
    n = len(th)
    for s in range(steps):
        sig = noise * (1 - s/steps) if anneal else noise
        d = np.zeros(n)
        for i in range(n):
            d[i] = K/n * np.sum(np.sin(th - th[i]))
        if nucleus is not None:
            d += Kn * np.sin(nucleus - th)
        th = th + dt*d
        if sig > 0 and rng is not None:
            th = th + rng.normal(0, sig*np.sqrt(dt), n)
    return th

def gate(state, identity, consent, metric):
    # metric never gates; identity AND consent only
    if identity and consent:
        return state + 1.0
    return state

def fingerprint(phases):
    return np.concatenate([np.cos(phases), np.sin(phases)])

def corr(a, b):
    a = np.asarray(a,float); b=np.asarray(b,float)
    a=a-a.mean(); b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>0 else 0.0

def calibrate(true_angle, axes, noise, rng):
    # measure cos/sin projections on mirror axes, reconstruct angle
    meas = np.cos(true_angle - axes) + rng.normal(0, noise, len(axes))
    # least squares for [cos, sin]
    A = np.column_stack([np.cos(axes), np.sin(axes)])
    sol, *_ = np.linalg.lstsq(A, meas, rcond=None)
    return float(np.arctan2(sol[1], sol[0]))

def ang_err(a,b):
    return float(abs((a-b+np.pi)%(2*np.pi)-np.pi))
