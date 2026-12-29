# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np
from trideep import audit, bubble, competition
r,c=audit(list(range(2026123010,2026123018)))
assert sum(c.values())==17
assert abs(r['D6a']+1)<1e-9 and r['D6R']>0.99
assert r['D4']==0.0
assert competition(0.9,np.random.default_rng(1),50)>0.9
print("deep tests 4/4")
