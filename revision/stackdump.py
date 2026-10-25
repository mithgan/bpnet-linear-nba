"""Importing this makes   kill -USR1 <pid>   print where every Python thread of a running revision
script is, into its log, without stopping it.

Added 13 Oct after calibration.py's smoke test sat for twenty minutes with one busy thread and
nothing printed: WSL here has no debugger and does not let one process inspect another, so the
only way to learn which call a run is stuck in is for the run to say so itself.
"""
import faulthandler
import signal
import sys

if hasattr(signal, 'SIGUSR1'):
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
