"""Install (download) a model's checkpoint ahead of loading it: the panel's Install button.

Runs scripts/install_openpi_model.sh in its own process, one install at a time. Installed or not is read from
the cache itself (ModelSpec.checkpoint_cached), so a checkpoint downloaded by a first Load counts too.
"""
from __future__ import annotations

import asyncio
import os
import re
import signal
import time
from pathlib import Path
from typing import Callable

from .catalog import ModelSpec
from .process_mgr import ManagedProcess


# gsutil's progress line, e.g. "[13/20 files][477.8 MiB/ 11.6 GiB]   4% Done"
_PROGRESS = re.compile(r"\[(\d+)/(\d+) files\]\[\s*([\d.]+ \w+)/\s*([\d.]+ \w+)\]\s*(\d+)% Done")


def _progress(log_line: str) -> str:
    m = None
    for m in _PROGRESS.finditer(log_line):
        pass
    if m is None:
        return ""
    files, total_files, got, total, pct = m.groups()
    return f"{pct}% · {got} of {total} · {files}/{total_files} files"


def _log_tail(path: Path, n: int = 4096) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - n))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _kill_group(pgid: int) -> None:
    """gsutil -m runs worker processes that can outlive the downloader when it is stopped: clear the whole group."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.5)


class ModelInstaller:
    def __init__(self, repo_root: Path, on_change: Callable[[], None]):
        self.repo_root = repo_root
        self._on_change = on_change
        self.model: ModelSpec | None = None      # model being installed
        self.detail = ""                         # progress / result line
        self.failed: dict[str, str] = {}         # model name -> error of its last install
        self._proc: ManagedProcess | None = None
        self._task: asyncio.Task | None = None

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def can_install(self, model: ModelSpec) -> bool:
        return model.server == "openpi" and str(model.raw.get("checkpoint", "")).startswith("gs://")

    def install(self, model: ModelSpec) -> None:
        if self.busy or not self.can_install(model) or model.checkpoint_cached():
            return
        self.model, self.detail = model, "starting download…"   # show it at once (the task starts next frame)
        self.failed.pop(model.name, None)
        self._task = asyncio.ensure_future(self._install(model))
        self._on_change()

    def cancel(self) -> None:
        if self.busy:
            self._task.cancel()

    def shutdown(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
        if self._proc:
            self._proc.stop_blocking()
            if self._proc.proc is not None:
                _kill_group(self._proc.proc.pid)
            self._proc = None

    async def _install(self, model: ModelSpec) -> None:
        ck = model.raw["checkpoint"]
        log = self.repo_root / "outputs" / "logs" / f"{model.name}_install.log"
        self._proc = ManagedProcess(f"{model.name} install",
                                    [str(self.repo_root / "scripts" / "install_openpi_model.sh"), ck],
                                    self.repo_root, log, env_keep=("OPENPI_DATA_HOME",))
        t0 = time.monotonic()
        try:
            self._proc.start()
            self._on_change()
            while self._proc.alive():
                await asyncio.sleep(2.0)
                prog = _progress(_log_tail(log)) or "starting"
                self.detail = f"downloading… {prog} · {time.monotonic() - t0:.0f} s"
                self._on_change()
            code = self._proc.proc.returncode
            if code == 0 and model.checkpoint_cached():
                self.detail = f"installed in {time.monotonic() - t0:.0f} s"
            else:
                last = self._proc.last_log_line()[:120]
                self.failed[model.name] = f"install failed (code {code}): {last}; see {log}"
                self.detail = ""
        except asyncio.CancelledError:
            if self._proc:
                await self._proc.stop()
            self.detail = "install cancelled"
            # the next install downloads into the same scratch folder again (gsutil overwrites what is there)
        except OSError as e:
            self.failed[model.name] = f"could not start install: {e}"
            self.detail = ""
        finally:
            if self._proc and self._proc.proc is not None:   # the group id is the downloader's pid (own session)
                await asyncio.get_event_loop().run_in_executor(None, _kill_group, self._proc.proc.pid)
            self._proc = None
            self.model = None
            self._on_change()
