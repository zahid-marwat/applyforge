"""Unified process supervisor for Ollama (Qwen4), ApplyForge GUI, and main.py."""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Callable

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_app_config

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class WindowsJobGroup:
    """
    Assigns spawned child processes to an OS-level Windows Job Object configured with
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so closing run.bat (even via the [X] button)
    terminates Ollama, GUI, and main.py process trees automatically.
    """

    def __init__(self) -> None:
        self._handle: int | None = None
        self._kernel32 = None
        if os.name == "nt":
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            job = k32.CreateJobObjectW(None, None)
            if job:
                info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                ok = k32.SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )
                if ok:
                    self._handle = job
                    self._kernel32 = k32
                else:
                    k32.CloseHandle(job)

    def assign(self, proc: subprocess.Popen[str]) -> None:
        if self._handle and self._kernel32 and proc.poll() is None:
            proc_handle = int(getattr(proc, "_handle", 0) or 0)
            if proc_handle:
                self._kernel32.AssignProcessToJobObject(self._handle, proc_handle)

    def close_and_kill_all(self) -> None:
        if self._handle and self._kernel32:
            try:
                self._kernel32.TerminateJobObject(self._handle, 0)
            except Exception:
                pass
            try:
                self._kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _ollama_health_ok(port: int) -> bool:
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/api/tags", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _stop_listener_on_port(port: int) -> None:
    """Terminate an existing local listener on `port` when --restart-ollama is requested."""
    if os.name != "nt":
        return
    try:
        ps = (
            f"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue "
            "| Select-Object -ExpandProperty OwningProcess -Unique"
        )
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for token in out.split():
            if token.isdigit() and int(token) != os.getpid():
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", token],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                time.sleep(0.6)
    except Exception:
        pass


def _resolve_ollama_launch_cmd() -> list[str] | None:
    configured = (load_app_config().env.ollama_bin_path or "ollama").strip()
    if Path(configured).exists():
        return [str(Path(configured)), "serve"]
    found = shutil.which(configured)
    if found:
        return [found, "serve"]
    if os.name == "nt":
        win_default = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if win_default.exists():
            return [str(win_default), "serve"]
    return None


def _stream_pipe(prefix: str, pipe: Any, stop_event: threading.Event) -> None:
    try:
        for raw_line in iter(pipe.readline, ""):
            if stop_event.is_set() and not raw_line:
                break
            line = raw_line.rstrip()
            if line:
                print(f"[{prefix}] {line}", flush=True)
    except Exception:
        pass


def _spawn_managed(
    *,
    name: str,
    cmd: list[str],
    job_group: WindowsJobGroup,
    env: dict[str, str],
    stop_event: threading.Event,
) -> subprocess.Popen[str]:
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    job_group.assign(proc)
    if proc.stdout is not None:
        t = threading.Thread(
            target=_stream_pipe,
            args=(name, proc.stdout, stop_event),
            daemon=True,
        )
        t.start()
    return proc


def run_stack(
    *,
    gui_port: int = 8765,
    ollama_port: int | None = None,
    main_mode: str = "scan",
    no_browser: bool = False,
    no_tls: bool = False,
    restart_ollama: bool = False,
    skip_ollama: bool = False,
    wait_ollama_sec: float = 30.0,
) -> int:
    cfg = load_app_config()
    eff_ollama_port = ollama_port or cfg.env.ollama_port or 11434
    stop_event = threading.Event()
    job_group = WindowsJobGroup()
    children: list[tuple[str, subprocess.Popen[str]]] = []
    cleanup_lock = threading.Lock()
    cleaned_up = False

    def shutdown_all(reason: str = "exit") -> None:
        nonlocal cleaned_up
        with cleanup_lock:
            if cleaned_up:
                return
            cleaned_up = True
            stop_event.set()
            print(f"\n[ApplyForge] Shutting down stack ({reason})...", flush=True)
            for name, proc in reversed(children):
                if proc.poll() is None:
                    print(f"[ApplyForge] Stopping {name} (PID {proc.pid})...", flush=True)
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            deadline = time.monotonic() + 3.0
            for _, proc in children:
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.1)
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            job_group.close_and_kill_all()
            print("[ApplyForge] All managed processes closed.", flush=True)

    # Register Windows console control handler so clicking [X] on cmd.exe closes everything cleanly
    _handler_ref = None
    if os.name == "nt":
        HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _ctrl_handler(ctrl_type: int) -> bool:
            if ctrl_type in (0, 1, 2, 5, 6):  # CTRL_C, BREAK, CLOSE, LOGOFF, SHUTDOWN
                shutdown_all(f"win32 ctrl event {ctrl_type}")
                return True
            return False

        _handler_ref = HANDLER_ROUTINE(_ctrl_handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_handler_ref, True)

    def _sig_handler(signum: int, _frame: object) -> None:
        shutdown_all(f"signal {signum}")

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    try:
        base_env = os.environ.copy()
        base_env["PYTHONUNBUFFERED"] = "1"
        base_env["APPLYFORGE_GUI_PORT"] = str(gui_port)
        if no_browser:
            base_env["APPLYFORGE_GUI_NO_BROWSER"] = "1"
        if no_tls:
            base_env["APPLYFORGE_GUI_NO_TLS"] = "1"

        # 1. Start Ollama on configured port (or adopt/restart existing)
        if skip_ollama:
            print("[OLLAMA] Skipped (--skip-ollama).", flush=True)
        elif restart_ollama and _is_port_open("127.0.0.1", eff_ollama_port):
            print(f"[OLLAMA] Restarting existing listener on port {eff_ollama_port}...", flush=True)
            _stop_listener_on_port(eff_ollama_port)

        if not skip_ollama and _ollama_health_ok(eff_ollama_port):
            print(
                f"[OLLAMA] Already running at http://127.0.0.1:{eff_ollama_port}/v1 "
                "(pass --restart-ollama to let run.bat manage and close it).",
                flush=True,
            )
        elif not skip_ollama:
            ollama_cmd = _resolve_ollama_launch_cmd()
            if ollama_cmd:
                ollama_env = base_env.copy()
                ollama_env["OLLAMA_HOST"] = f"127.0.0.1:{eff_ollama_port}"
                print(
                    f"[OLLAMA] Starting local Ollama server ({cfg.env.local_llm_model}) on http://127.0.0.1:{eff_ollama_port}/v1 ...",
                    flush=True,
                )
                ollama_proc = _spawn_managed(
                    name="OLLAMA",
                    cmd=ollama_cmd,
                    job_group=job_group,
                    env=ollama_env,
                    stop_event=stop_event,
                )
                children.append(("OLLAMA", ollama_proc))
            else:
                print("[OLLAMA] Ollama binary not found; GUI & main will use Gemini/fallback.", flush=True)

        # 2. Start ApplyForge Web Control Center (gui.py)
        gui_cmd = [sys.executable, str(ROOT / "gui.py")]
        gui_scheme = "http" if (no_tls or not cfg.remote_access.use_tls) else "https"
        print(f"[GUI] Starting ApplyForge Control Center at {gui_scheme}://127.0.0.1:{gui_port} ...", flush=True)
        gui_proc = _spawn_managed(
            name="GUI",
            cmd=gui_cmd,
            job_group=job_group,
            env=base_env,
            stop_event=stop_event,
        )
        children.append(("GUI", gui_proc))

        # Wait briefly for Ollama if main_mode requires LLM inference (tailor/apply/full)
        if main_mode.lower() not in {"scan", "status", "none"} and any(n == "OLLAMA" for n, _ in children):
            wait_deadline = time.monotonic() + max(0.0, wait_ollama_sec)
            while not stop_event.is_set() and time.monotonic() < wait_deadline:
                if _ollama_health_ok(eff_ollama_port):
                    print(f"[OLLAMA] Ready at http://127.0.0.1:{eff_ollama_port}/v1", flush=True)
                    break
                ollama_p = next(p for n, p in children if n == "OLLAMA")
                if ollama_p.poll() is not None:
                    break
                time.sleep(0.5)

        # 3. Run main.py initial pipeline step (unless --main-mode none)
        main_proc: subprocess.Popen[str] | None = None
        if main_mode.lower() != "none" and not stop_event.is_set():
            main_cmd = [sys.executable, str(ROOT / "main.py"), "--mode", main_mode]
            if main_mode == "scan":
                main_cmd.append("--no-llm-scan")
            print(f"[MAIN] Starting main.py --mode {main_mode} ...", flush=True)
            main_proc = _spawn_managed(
                name="MAIN",
                cmd=main_cmd,
                job_group=job_group,
                env=base_env,
                stop_event=stop_event,
            )
            children.append(("MAIN", main_proc))

        print(
            "\n[ApplyForge] Stack active. Close this window [X], press Ctrl+C, or type 'q' + Enter "
            "(or type a main.py mode: scan / tailor / apply / status) to manage:\n",
            flush=True,
        )

        # Interactive command thread so user can also trigger main.py runs or type 'q'
        def _stdin_loop() -> None:
            try:
                while not stop_event.is_set():
                    line = sys.stdin.readline()
                    if not line:
                        # EOF (e.g., non-interactive pipe); keep running until signal or window close
                        return
                    cmd_word = line.strip().lower()
                    if cmd_word in {"q", "quit", "exit", "stop"}:
                        shutdown_all("user requested quit")
                        return
                    if cmd_word in {"scan", "tailor", "apply", "status", "bootstrap-chrome"}:
                        p = _spawn_managed(
                            name="MAIN",
                            cmd=[sys.executable, str(ROOT / "main.py"), "--mode", cmd_word],
                            job_group=job_group,
                            env=base_env,
                            stop_event=stop_event,
                        )
                        children.append(("MAIN", p))
            except Exception:
                return

        if sys.stdin and not sys.stdin.closed:
            threading.Thread(target=_stdin_loop, daemon=True).start()

        # Monitor until user quits or GUI exits
        main_reported = False
        while not stop_event.is_set():
            if main_proc is not None and not main_reported and main_proc.poll() is not None:
                main_reported = True
                print(
                    f"[MAIN] Initial main.py run finished (exit {main_proc.returncode}). "
                    "GUI & Ollama remain active.",
                    flush=True,
                )
            if gui_proc.poll() is not None:
                print(f"[GUI] Exited with code {gui_proc.returncode}; closing stack.", flush=True)
                break
            time.sleep(0.5)
    finally:
        shutdown_all("supervisor exit")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch Ollama (Qwen4), ApplyForge GUI, and main.py together under one managed job."
    )
    parser.add_argument("--gui-port", type=int, default=8765)
    parser.add_argument("--ollama-port", type=int, default=None)
    parser.add_argument(
        "--main-mode",
        default="scan",
        help="Initial main.py mode (scan | tailor | apply | status | none).",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-tls", action="store_true", help="Serve plain HTTP locally instead of HTTPS/WSS.")
    parser.add_argument(
        "--restart-ollama",
        action="store_true",
        help="If Ollama is already running on its port, restart it so run.bat owns and closes it.",
    )
    parser.add_argument("--skip-ollama", action="store_true", help="Skip launching Ollama server.")
    args = parser.parse_args()
    raise SystemExit(
        run_stack(
            gui_port=args.gui_port,
            ollama_port=args.ollama_port,
            main_mode=args.main_mode,
            no_browser=args.no_browser,
            no_tls=args.no_tls,
            restart_ollama=args.restart_ollama,
            skip_ollama=args.skip_ollama,
        )
    )


if __name__ == "__main__":
    main()
