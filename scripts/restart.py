python3 - "$(jupyter --runtime-dir)" <<'PY'
import json
import os
import select
import signal
import sys
import tempfile
from pathlib import Path

pids = []
for path in Path(sys.argv[1]).glob("jpserver-*.json"):
    server = json.loads(path.read_text())
    if server["port"] == 8888 and Path(f"/proc/{server['pid']}").exists():
        pids.append(server["pid"])
if len(pids) != 1:
    raise SystemExit("Expected exactly one live Jupyter server on port 8888.")
pid = pids[0]
proc = Path(f"/proc/{pid}")
pidfd = os.pidfd_open(pid)
parent = next(
    line.split()[1]
    for line in (proc / "status").read_text().splitlines()
    if line.startswith("PPid:")
)
if (proc / "comm").read_text().strip() != "jupyter-lab" or Path(
    f"/proc/{parent}/comm"
).read_text().strip() != "start.sh":
    raise SystemExit("This is not the expected Prayogshala Runpod setup.")
args = (proc / "cmdline").read_bytes().split(b"\0")[:-1]
env = dict(
    item.split(b"=", 1)
    for item in (proc / "environ").read_bytes().split(b"\0")
    if item
)
exe, cwd = os.readlink(proc / "exe"), os.readlink(proc / "cwd")
log_fd, log_path = tempfile.mkstemp(prefix="jupyterlab-restart-", suffix=".log")
if os.fork():
    print(f"Restart scheduled. Log: {log_path}", flush=True)
    raise SystemExit(0)
os.setsid()
with open(os.devnull, "rb") as stdin:
    os.dup2(stdin.fileno(), 0)
os.dup2(log_fd, 1)
os.dup2(log_fd, 2)
os.close(log_fd)
poller = select.poll()
poller.register(pidfd, select.POLLIN)
signal.pidfd_send_signal(pidfd, signal.SIGTERM)
if not poller.poll(40_000):
    raise SystemExit("JupyterLab did not shut down within 40 seconds.")
os.close(pidfd)
os.chdir(cwd)
os.execve(exe, args, env)
PY
