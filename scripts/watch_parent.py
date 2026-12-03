"""Run a Python script, and stop it when a watched process exits (used for the policy server).

Usage: python watch_parent.py <script.py> [args...]
If VLA_WATCH_PID is set (the VLA Sim panel sets it to Isaac's PID), a background thread checks every 2 s
whether that process still exists. When it is gone (Isaac closed or crashed without Unload), the script gets
SIGINT, the same stop signal Unload sends, and is killed if it has not exited 15 s later. Without
VLA_WATCH_PID (e.g. a server started by hand), the script just runs.

The script runs in this same process (runpy), so signals sent to the server's process group reach it directly.
"""
import os
import runpy
import signal
import sys
import threading
import time

POLL_S = 2.0
GRACE_S = 15.0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:   # exists, owned by someone else
        return True
    return True


def _watch(pid: int) -> None:
    while _alive(pid):
        time.sleep(POLL_S)
    print(f"[watch_parent] process {pid} is gone; stopping the server", flush=True)
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(GRACE_S)
    print("[watch_parent] server did not stop; killing it", flush=True)
    os._exit(1)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: watch_parent.py <script.py> [args...]")
    # a process started in the background by a shell inherits "ignore SIGINT", and Python then installs no
    # KeyboardInterrupt handler; restore it so both Unload's SIGINT and the watchdog stop the server cleanly
    signal.signal(signal.SIGINT, signal.default_int_handler)
    pid = int(os.environ.get("VLA_WATCH_PID") or 0)
    if pid > 0:
        threading.Thread(target=_watch, args=(pid,), daemon=True, name="watch_parent").start()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
