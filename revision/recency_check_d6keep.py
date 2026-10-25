"""recency_check.py on the copy-forward-corrected labels, the KEEP bound (D6; see d6_labels.py and d6_corrected_labels.py).

A separate file only because run.sh names result files, logs and stores after the script: this one
writes recency_check_d6keep[_rep*][_quick].json and never touches recency_check.json.  Every argument is passed through;
--labels d6 is appended.  REVISION_REPLICATE is honoured by recency_check.py itself (queue_v3.sh's copy step
greps for that word before running a copy).
"""
import os
import runpy
import sys

import stackdump  # noqa: F401  (run.sh asks a silent run where it is only if the script has this hook)

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recency_check.py')
sys.argv = [TARGET] + [a for a in sys.argv[1:]] + ['--labels', 'd6keep']
runpy.run_path(TARGET, run_name='__main__')
