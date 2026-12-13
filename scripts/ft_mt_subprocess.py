"""Linux subprocess runner for the H200 container. The private root contains only the pytest runtime."""

import ctypes
import errno
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

TIMEOUT = 15
RUNTIME = Path("/tmp/ft_mt_pytest_runtime")


def child_environment(home):
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": home,
        "TMPDIR": home,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }


@contextmanager
def workspace(key, mode="container-subprocess"):
    with tempfile.TemporaryDirectory(prefix=f"ft_mt_{key[:12]}_", dir="/tmp") as tmp:
        jail = Path(tmp)
        if mode != "container-subprocess":
            if mode == "plain-subprocess" and linux_root():
                os.chown(jail, 65534, 65534)
            yield jail
            return
        shutil.copytree(RUNTIME, jail, dirs_exist_ok=True, copy_function=os.link, symlinks=True)
        sink = jail / "dev/null"
        sink.unlink()
        sink.touch(mode=0o666)
        sink.chmod(0o666)
        work = jail / "tmp" / jail.name
        work.mkdir(parents=True, mode=0o700)
        os.chown(work, 65534, 65534)
        yield work


MODES = ("auto", "bwrap", "container-subprocess", "plain-subprocess")


def linux_root():
    return sys.platform.startswith("linux") and os.geteuid() == 0


def resolve_mode(mode):
    if mode != "auto":
        return mode
    if sys.platform.startswith("linux"):
        if (RUNTIME / "usr/bin/python3").is_file() and (RUNTIME / "dev/null").exists() and linux_root():
            try:
                ctypes.CDLL("libseccomp.so.2")
            except OSError:
                pass
            else:
                return "container-subprocess"
        if shutil.which("bwrap"):
            with suppress(OSError, subprocess.TimeoutExpired):
                probe = subprocess.run(
                    ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "/bin/true"],
                    capture_output=True, timeout=TIMEOUT, check=False,
                )
                if probe.returncode == 0:
                    return "bwrap"
    return "plain-subprocess"


def run_plain(root, command, timeout=TIMEOUT):
    """Use a clean workspace, not a filesystem or network security boundary."""
    privileges = {"user": 65534, "group": 65534, "extra_groups": []} if linux_root() else {}
    with tempfile.TemporaryFile() as output, subprocess.Popen(
        command, cwd=root, env=child_environment(str(root)),
        stdin=subprocess.DEVNULL, stdout=output, stderr=output, start_new_session=True, **privileges,
    ) as process:
        try:
            code = process.wait(timeout=timeout)
        finally:
            # Also reap descendants from candidates that exit before their children.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        output.seek(0, os.SEEK_END)
        output.seek(max(0, output.tell() - 8192))
        return subprocess.CompletedProcess(command, code, output.read().decode(errors="replace"), "")


def child(jail, work, args):
    # Run before importing workspace code. Dropping capabilities alone leaves sockets available.
    if os.geteuid() != 0:
        raise RuntimeError("container-subprocess requires root to enter the private filesystem and drop privileges")
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp initialization failed")
    for name in (b"socket", b"socketpair", b"clone", b"clone3", b"fork", b"vfork", b"ptrace", b"io_uring_setup"):
        nr = sec.seccomp_syscall_resolve_name(name)
        if nr >= 0 and sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0):
            raise RuntimeError("seccomp rule failed")
    os.chroot(jail)
    os.chdir(work)
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    if sec.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")
    for kind, n in [
        (resource.RLIMIT_CPU, 10),
        (resource.RLIMIT_FSIZE, 2 << 20),
        (resource.RLIMIT_AS, 512 << 20),
        (resource.RLIMIT_NPROC, 1),
        (resource.RLIMIT_CORE, 0),
    ]:
        resource.setrlimit(kind, (n, n))
    os.execve("/usr/bin/python3", ["python3", "-B", "-s", "-m", "pytest", *args], child_environment(work))


def run(root, command, timeout=TIMEOUT):
    jail = root.parent.parent
    home = "/tmp/" + root.name
    cmd = [
        sys.executable,
        "-I",
        "-S",
        str(Path(__file__).resolve()),
        str(jail),
        home,
        *command[command.index("pytest") + 1 :],
    ]
    with tempfile.TemporaryFile() as output:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=child_environment(home),
            cwd="/",
            timeout=timeout,
            check=False,
        )
        output.seek(0)
        log = output.read().decode(errors="replace")
    if result.returncode == 1 and ("Traceback (most recent call last):" in log and "ft_mt_subprocess.py" in log):
        raise RuntimeError(log)
    return subprocess.CompletedProcess(cmd, result.returncode, log, "")


if __name__ == "__main__":
    child(sys.argv[1], sys.argv[2], sys.argv[3:])
