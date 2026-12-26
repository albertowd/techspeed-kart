"""Watches the computer while the videos are recorded (tools/kart_video.py and the tracks' race videos start it), to narrow
down the freezes: three times on 2026-12-08 Windows froze (the mouse still moving, nothing else) while takes were recorded one
after another. Each time an Assetto Corsa killed at the end of a take was followed by one that loaded very slowly (its
sound bank 18 s, 114 s before DLSS) and then hung, its process gone but still listed (stuck in a driver), and soon after
the desktop froze. Windows logged no crash and no driver reset.

    python tools/video_watch.py [--parent PID] [--linger SECONDS]

Writes build/video/watch/<date>.log, a line a second, each written to the disk at once (a frozen computer is
switched off, and whatever wasn't on the disk is lost):
  - the games (acs.exe, BeamNG.drive), OBS, Windows' audio engine (audiodg), the desktop's compositor (dwm) and Game
    Bar's processes: threads, CPU, memory, handles, and whether a process has exited but is still listed (stuck);
  - the graphics card (nvidia-smi: load, memory, temperature, power, clock, power state), or that nvidia-smi itself
    didn't answer in 5 s (the driver stuck);
  - the latest line of Assetto Corsa's, CSP's and BeamNG's logs when they change: how far a game got.
A game stuck for 5 s is written STUCK, with what nvidia-smi -q and tasklist /v say then (in watch/stuck_<time>/), and
watch/save_trace is made: tools/dev/hang_trace.ps1, if it runs (as an administrator), then saves Windows' own trace of
the last minutes (the graphics driver's, the audio's, every thread's waits) as watch/hang_<time>.etl, for Windows
Performance Analyzer.

--parent: the recorder it watches for (another adds itself to watch/parents); it stops --linger seconds (180)
after the last has ended, so the pause between two takes and the next launch are watched too. One runs at a time
(watch/watch.pid).
"""
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WATCH = os.path.join(os.path.dirname(HERE), "build", "video", "watch")
PIDFILE = os.path.join(WATCH, "watch.pid")
PARENTS = os.path.join(WATCH, "parents")
TRACE_FLAG = os.path.join(WATCH, "save_trace")

GAMES = ("acs.exe", "beamng.drive.x64.exe", "beamng.drive.exe")
OTHERS = ("obs64.exe", "audiodg.exe", "dwm.exe", "gamebar.exe", "gamebarftserver.exe", "xboxgamebarwidgets.exe")
STUCK_AFTER = 5             # s a game has exited but is still listed before it is called stuck
GPU_TIMEOUT = 5             # s nvidia-smi has to answer
DOCS = os.path.join(os.path.expanduser("~"), "OneDrive", "Documents")
LOGS = {
    "ac": os.path.join(DOCS, "Assetto Corsa", "logs", "log.txt"),
    "csp": os.path.join(DOCS, "Assetto Corsa", "logs", "custom_shaders_patch.log"),
    "bng": os.path.join(os.environ.get("LOCALAPPDATA", ""), "BeamNG", "BeamNG.drive", "current", "beamng.log"),
}
NVSMI = r"C:\Windows\System32\nvidia-smi.exe"
GPU_QUERY = "utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.gr,pstate"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
TH32CS_SNAPPROCESS = 0x2
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
STILL_ACTIVE = 259


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
k32.OpenProcess.restype = wt.HANDLE


def processes():
    """{pid: (name in lower case, threads)} of every process listed."""
    out = {}
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap in (None, wt.HANDLE(-1).value):
        return out
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            out[e.th32ProcessID] = (e.szExeFile.lower(), e.cntThreads)
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    return out


def details(pid):
    """A process's exit code (STILL_ACTIVE while it runs), CPU seconds, working set (MB) and handles; None where it
    can't be opened (another user's, a protected one)."""
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid) or \
        k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        code = wt.DWORD()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        c, x, kern, user = wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
        cpu = None
        if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(x), ctypes.byref(kern), ctypes.byref(user)):
            ft = lambda f: (f.dwHighDateTime << 32 | f.dwLowDateTime) / 1e7   # noqa: E731
            cpu = ft(kern) + ft(user)
        mem = PROCESS_MEMORY_COUNTERS()
        mem.cb = ctypes.sizeof(mem)
        ws = mem.WorkingSetSize / 2**20 if psapi.GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb) else None
        handles = wt.DWORD()
        hc = handles.value if k32.GetProcessHandleCount(h, ctypes.byref(handles)) else None
        return code.value, cpu, ws, hc
    finally:
        k32.CloseHandle(h)


class Gpu:
    """nvidia-smi's answer, asked in a thread of its own (it hangs when the driver does): the last answer, or how
    long it has been waiting."""

    def __init__(self):
        self.text, self.asked = "gpu ?", None
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            self.asked = time.time()
            try:
                r = subprocess.run([NVSMI, "--query-gpu=" + GPU_QUERY, "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=60, check=False,
                                   creationflags=0x08000000)
                u, m, t, p, clk, ps = [s.strip() for s in r.stdout.strip().split(",")][:6]
                self.text = "gpu %s%% %sMB %sC %sW %sMHz %s" % (u, m, t, p, clk, ps)
            except Exception as e:            # noqa: BLE001  (a timeout, no nvidia-smi, an odd answer: all to log)
                self.text = "gpu error: %s" % type(e).__name__
            self.asked = None
            time.sleep(1)

    def now(self):
        if self.asked and time.time() - self.asked > GPU_TIMEOUT:
            return "gpu NOT ANSWERING for %.0f s" % (time.time() - self.asked)
        return self.text


class Tail:
    """A log's last line, when it has changed (the game writes it as it loads)."""

    def __init__(self, path):
        self.path, self.size = path, None

    def changed(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return None
        if size == self.size:
            return None
        start = self.size if self.size is not None and size > self.size else max(0, size - 4096)
        self.size = size
        with open(self.path, "rb") as f:
            f.seek(start)
            lines = [s.strip() for s in f.read().decode("utf-8", "replace").splitlines() if s.strip()]
        return lines[-1][:220] if lines else None


def alive(pid):
    d = details(pid)
    return d is not None and d[0] == STILL_ACTIVE


def parents():
    try:
        with open(PARENTS, encoding="utf-8") as f:
            return [int(s) for s in f.read().split()]
    except (OSError, ValueError):
        return []


def dump(stamp, pid, name):
    """What the driver and Windows say with a game stuck: into watch/stuck_<stamp>/, and the flag for the trace."""
    folder = os.path.join(WATCH, "stuck_" + stamp)
    os.makedirs(folder, exist_ok=True)
    for file, cmd in (("nvidia-smi.txt", [NVSMI, "-q"]), ("tasklist.txt", ["tasklist", "/v"])):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False, creationflags=0x08000000)
            text = r.stdout
        except Exception as e:                # noqa: BLE001
            text = "didn't answer: %s\n" % type(e).__name__
        with open(os.path.join(folder, file), "w", encoding="utf-8") as f:
            f.write(text)
    with open(TRACE_FLAG, "w", encoding="utf-8") as f:
        f.write("%s %d %s\n" % (stamp, pid, name))
    return folder


def main():
    args = sys.argv[1:]
    parent = int(args[args.index("--parent") + 1]) if "--parent" in args else None
    linger = float(args[args.index("--linger") + 1]) if "--linger" in args else 180.0
    os.makedirs(WATCH, exist_ok=True)
    with open(PIDFILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    out = open(os.path.join(WATCH, time.strftime("%Y-%m-%d") + ".log"), "a", encoding="utf-8")

    def write(line):
        out.write(time.strftime("%H:%M:%S ") + line + "\n")
        out.flush()
        os.fsync(out.fileno())

    write("watching (pid %d, for %s)" % (os.getpid(), parent or "nobody: until stopped"))
    gpu, tails = Gpu(), {k: Tail(p) for k, p in LOGS.items()}
    for t in tails.values():
        t.changed()                           # (from here on: what is new)
    cpu_before, t_before = {}, time.time()
    exited_since, stuck = {}, set()
    last_parent = time.time()
    try:
        while True:
            now = time.time()
            procs = processes()
            parts = []
            for pid, (name, threads) in sorted(procs.items(), key=lambda kv: kv[1][0]):
                if name not in GAMES and name not in OTHERS:
                    continue
                d = details(pid)
                if d is None:
                    parts.append("%s %d thr %d (closed to us)" % (name, pid, threads))
                    continue
                code, cpu, ws, hc = d
                share = ""
                if cpu is not None and pid in cpu_before:
                    share = " cpu %.0f%%" % (100 * (cpu - cpu_before[pid]) / max(1e-3, now - t_before))
                if cpu is not None:
                    cpu_before[pid] = cpu
                state = "" if code == STILL_ACTIVE else " EXITED(%d) but listed" % code
                parts.append("%s %d thr %d%s ws %s h %s%s" % (name, pid, threads, share,
                                                              "%.0fMB" % ws if ws is not None else "?", hc, state))
                if name in GAMES and code != STILL_ACTIVE:
                    exited_since.setdefault(pid, now)
                    if now - exited_since[pid] >= STUCK_AFTER and pid not in stuck:
                        stuck.add(pid)
                        stamp = time.strftime("%Y%m%d_%H%M%S")
                        write("STUCK: %s %d exited %.0f s ago and is still listed (%d threads): saving what the "
                              "driver says" % (name, pid, now - exited_since[pid], threads))
                        write("STUCK: saved to %s; trace asked for (save_trace)" % dump(stamp, pid, name))
            cpu_before = {p: c for p, c in cpu_before.items() if p in procs}
            t_before = now
            write(" | ".join(parts + [gpu.now()]))
            for key, t in tails.items():
                line = t.changed()
                if line:
                    write("  %s> %s" % (key, line))
            # (stop: --linger seconds after the last video_record.py watched for has ended)
            if parent is not None:
                if any(alive(p) for p in [parent] + parents()):
                    last_parent = now
                elif now - last_parent > linger:
                    write("no recording for %.0f s: done" % linger)
                    break
            time.sleep(max(0.0, 1.0 - (time.time() - now)))
    finally:
        out.close()
        for f in (PIDFILE, PARENTS):
            try:
                os.remove(f)
            except OSError:
                pass


def ensure_running(parent):
    """Starts the watcher for the recording parent, or adds parent to the one running (tools/video_record.py)."""
    os.makedirs(WATCH, exist_ok=True)
    try:
        with open(PIDFILE, encoding="utf-8") as f:
            running = int(f.read().strip())
    except (OSError, ValueError):
        running = None
    if running and alive(running):
        with open(PARENTS, "a", encoding="utf-8") as f:
            f.write("%d\n" % parent)
        return running
    flags = 0x00000008 | 0x00000200 | 0x08000000      # DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--parent", str(parent)], creationflags=flags,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return p.pid


def stuck_game():
    """A game process that has exited but is still listed (stuck in a driver: a reboot is needed), as 'name pid', or
    None."""
    for pid, (name, threads) in processes().items():
        if name in GAMES:
            d = details(pid)
            if d is not None and d[0] != STILL_ACTIVE:
                return "%s %d (%d threads)" % (name, pid, threads)
    return None


if __name__ == "__main__":
    main()
