"""feature_tiers.py on the episode-aware label (see LABEL in its docstring and episode_label.py).

A separate file only because run.sh names result files, logs and stores after the script: this
one writes feature_tiers_ep[_rep*][_quick].json and never touches feature_tiers.json.  Every
argument is passed through; --label episode is appended.  REVISION_REPLICATE is honoured by
feature_tiers.py itself (queue_v3.sh's copy step greps for that word before running a copy).
"""
import os
import runpy
import sys

import stackdump  # noqa: F401  (run.sh asks a silent run where it is only if the script has this hook)

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feature_tiers.py')
sys.argv = [TARGET] + [a for a in sys.argv[1:]] + ['--label', 'episode']
runpy.run_path(TARGET, run_name='__main__')
