# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np
from triangle import *
def test_order():
    assert order(np.zeros(3))==1.0
    assert order([0,2*np.pi/3,4*np.pi/3])<1e-12
def test_gate():
    assert gate(0,False,True,0.99)==0
    assert gate(0,True,True,0.10)==1
def test_proxy_sign():
    tri=positions(3)
    assert centroid_proxy(np.zeros(3),tri)>0.9
    assert centroid_proxy(np.full(3,np.pi),tri)<-0.9
def test_mirror():
    ph=np.array([0.3,-1.2,2.0]); assert abs(order(ph)-order(-ph))<1e-12
def test_simulate():
    th=simulate([0,0.1,-0.1],steps=400); assert order(th)>0.99
if __name__=="__main__":
    for f in [test_order,test_gate,test_proxy_sign,test_mirror,test_simulate]:
        f(); print(f.__name__,"ok")
    print("5/5")
