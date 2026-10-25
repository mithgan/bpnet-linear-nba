"""feature_tiers.py on the corrected labels (d6keep; d6_labels.py), episode-aware label.  The keep bound is the paper's primary label from 10-23.

A separate file only because run.sh names result files, logs and stores after the script: this one writes
feature_tiers_ep_d6keep[_rep*][_quick].json.  Every argument is passed through; --label episode --labels d6keep is appended.
REVISION_REPLICATE is honoured by feature_tiers.py itself (queue_v3.sh's copy step greps for that word).
"""
import os
import runpy
import sys

import stackdump  # noqa: F401

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feature_tiers.py')
sys.argv = [TARGET] + [a for a in sys.argv[1:]] + ['--label', 'episode', '--labels', 'd6keep']
runpy.run_path(TARGET, run_name='__main__')
