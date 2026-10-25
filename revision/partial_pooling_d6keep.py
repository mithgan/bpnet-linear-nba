"""partial_pooling.py on the corrected (keep-bound) labels (d6_labels.py).  The paper's primary analysis from 10-23.

A separate file only because run.sh names result files, logs and stores after the script: this one writes
partial_pooling_d6keep[_rep*][_quick].json.  Every argument is passed through; --labels d6keep is appended.
REVISION_REPLICATE is honoured by partial_pooling.py itself (queue_v3.sh's copy step greps for that word).
"""
import os
import runpy
import sys

import stackdump  # noqa: F401

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'partial_pooling.py')
sys.argv = [TARGET] + [a for a in sys.argv[1:]] + ['--labels', 'd6keep']
runpy.run_path(TARGET, run_name='__main__')
