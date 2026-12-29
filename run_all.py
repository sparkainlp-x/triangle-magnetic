# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import subprocess, sys
for cmd in [[sys.executable,"audit.py"],[sys.executable,"audit_v2.py"],[sys.executable,"test_triangle.py"],[sys.executable,"deep/trideep.py"],[sys.executable,"deep/audit_deep_v2.py"],[sys.executable,"deep/test_deep.py"]]:
    print(">", " ".join(cmd)); subprocess.check_call(cmd)
print("run_all complete")
