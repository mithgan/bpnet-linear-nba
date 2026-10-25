"""no_same_game.py on the copy-forward-corrected labels, KEEP bound (D6; d6_labels.py), episode-aware label.

A separate file only because run.sh names result files, logs and stores after the script: this one
writes no_same_game_ep_d6keep[_rep*][_quick].json.  Every argument is passed through; --label episode --labels d6keep is appended.
REVISION_REPLICATE is honoured by no_same_game.py itself (queue_v3.sh's copy step greps for that word).
"""
import os
import runpy
import sys

import stackdump  # noqa: F401

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'no_same_game.py')
sys.argv = [TARGET] + [a for a in sys.argv[1:]] + ['--label', 'episode', '--labels', 'd6keep']
runpy.run_path(TARGET, run_name='__main__')
