"""Run a script as a chain of short worker processes under one light supervisor.

WHY.  calibration.py hung once in three passes at the first CatBoost fit that came after BPNet
trainings in a process already holding CatBoost's thread pool (13 October; see calibration.py).
The suspicion is the mix of forked data-loader workers and live threads in one long-lived
process.  Changing the harness or its settings to test that would be a change to what is fitted;
moving the process boundaries is not.  So a script that keeps its fits on disk (pred_store.py)
can do one block of fits per process and let the next process pick the files up.

HOW.  The script calls supervise() before it imports anything heavy.
  * Started normally, that call never returns: the process becomes the supervisor.  It starts a
    worker (the same script with --worker added), waits, and starts another each time a worker
    exits with status AGAIN, adding --continued from the second worker on.  Any other exit status
    ends the chain and becomes the supervisor's own.  The supervisor holds no model and no GPU
    context, so there is still only one heavy process at a time.
  * In a worker the call returns at once and the script runs.  When a block is fitted and stored
    the worker calls hand_over(), which exits with AGAIN.
  * Output is inherited, so the log is one file.  SIGUSR1 (the "where are you?" signal that
    run.sh sends a silent run, see stackdump.py) and SIGTERM / SIGINT are passed on to the worker,
    so the runner's stall watchdog works on the chain exactly as on a single process, and stopping
    the supervisor stops the worker.
  * A chain that hands over more than `limit` times is stopped: a worker that cannot store its
    block would otherwise fit the same block for ever.
"""
import os
import signal
import subprocess
import sys

AGAIN = 75          # EX_TEMPFAIL: "not finished, start me again"


def supervise(limit=40):
    if '--worker' in sys.argv:
        return
    state = {'child': None, 'stop': None}

    def pass_on(signum, _frame):
        if signum != getattr(signal, 'SIGUSR1', None):
            state['stop'] = signum
        child = state['child']
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    for name in ('SIGUSR1', 'SIGTERM', 'SIGINT'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), pass_on)
    script = os.path.abspath(sys.argv[0])
    n = 0
    while True:
        if state['stop'] is not None:           # a stop that arrived between two workers
            sys.exit(128 + int(state['stop']))
        args = [sys.executable, '-u', script] + sys.argv[1:] + ['--worker'] + (['--continued'] if n else [])
        env = dict(os.environ, FRESH_PROCESS_BEFORE=str(n))
        state['child'] = subprocess.Popen(args, env=env)
        if state['stop'] is not None:           # ... or while this one was being started
            state['child'].send_signal(state['stop'])
        rc = state['child'].wait()
        if state['stop'] is not None:
            sys.exit(128 + int(state['stop']))
        if rc != AGAIN:
            sys.exit(rc if rc >= 0 else 128 - rc)
        n += 1
        if n > limit:
            print('fresh_process: %d hand-overs and still not finished; stopping' % n, flush=True)
            sys.exit(1)


def processes_before():
    """How many workers ran before this one in the same chain (0 in the first, or when the script
    was started with --worker by hand)."""
    return int(os.environ.get('FRESH_PROCESS_BEFORE', '0'))


def hand_over():
    """End this worker so that a fresh one continues.  Only meaningful under supervise(): a script
    started with --worker by hand simply stops, with status AGAIN."""
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(AGAIN)
