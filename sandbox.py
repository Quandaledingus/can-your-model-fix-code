import json
import os
import resource
import secrets
import subprocess
import sys
import sysconfig

PY = sys.base_prefix
SITE = sysconfig.get_paths()["purelib"]
# /lib and /lib64 point to different places on Arch and Debian. numpy is only there if it's installed
LINKS = [x for p in ("/lib", "/lib64") if os.path.islink(p) for x in ("--symlink", os.readlink(p).lstrip("/"), p)]
LINKS += [x for p in ("numpy", "numpy.libs") if os.path.isdir(f"{SITE}/{p}") for x in ("--ro-bind", f"{SITE}/{p}", f"/np/{p}")]

# runs inside the sandbox: one forked child per program, each with its own process group, limits and temp dir
RUNNER = r'''
import json, os, resource, select, shutil, signal, sys, time
sys.path.append("/np")
import collections, functools, heapq, itertools, math, random, re, typing
jobs, wall = json.loads(sys.stdin.read())
if any("numpy" in c for c, _ in jobs):
    import numpy
os.close(0); os.open("/dev/null", 0)
out = os.dup(1)
null = os.open("/dev/null", 1)
os.dup2(null, 1)
res = []
for n, (code, key) in enumerate(jobs):
    r, w = os.pipe()
    er, ew = os.pipe()
    d = f"/tmp/{n}"
    os.mkdir(d)
    pid = os.fork()
    if pid == 0:
        os.setpgid(0, 0)
        os.close(out); os.close(r); os.close(er)
        os.dup2(w, 1); os.dup2(ew, 2)
        os.chdir(d)
        for k, v in ((resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_CPU, int(wall)), (resource.RLIMIT_FSIZE, 1 << 20)):
            resource.setrlimit(k, (v, v))
        del jobs, res
        try:
            exec(compile(code, "<string>", "exec"), {"__name__": "__main__"})
            os.write(1, ("\n" + key).encode())
        except BaseException as e:
            os.write(2, f"\n{type(e).__name__}: {str(e)[:150]}".encode("utf8", "replace"))
        os._exit(0)
    os.close(w); os.close(ew)
    buf, live, end = {r: b"", er: b""}, {r, er}, time.time() + wall
    while live and time.time() < end:
        for f in select.select(list(live), [], [], max(0, end - time.time()))[0]:
            b = os.read(f, 65536)
            buf[f] = (buf[f] + b)[-4096:]
            if not b:
                live.discard(f)
    late = bool(live)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    os.waitpid(pid, 0)
    os.close(r); os.close(er)
    shutil.rmtree(d, ignore_errors=True)
    ok = not late and buf[r].endswith(key.encode())
    err = buf[er].decode("utf8", "replace").strip().splitlines()
    res.append((ok, "" if ok else "timeout" if late else (err or ["no output"])[-1][:200], buf[er].decode("utf8", "replace")))
os.write(out, json.dumps(res).encode())
'''


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_chunk(codes, wall=10, full=False, seed=0):
    # the key has to come out at the end, so an early exit doesn't count as a pass
    jobs = [(c, secrets.token_hex(8)) for c in codes]
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr",
           *LINKS, "--ro-bind", PY, "/py",
           "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "PYTHONHASHSEED", str(seed),
           "--proc", "/proc", "--dev", "/dev", "--size", "67108864", "--tmpfs", "/tmp", "--chdir", "/tmp",
           "/py/bin/python3", "-s", "-P", "-W", "ignore", "-c", RUNNER]
    try:
        p = subprocess.run(cmd, input=json.dumps([jobs, wall]).encode(), capture_output=True,
                           timeout=wall * len(jobs) + 20, preexec_fn=limits)
        res = json.loads(p.stdout)
        assert len(res) == len(codes)
        return [tuple(r) if full else tuple(r[:2]) for r in res]
    except (subprocess.TimeoutExpired, ValueError, AssertionError):
        if len(codes) == 1:
            return [(False, "sandbox died", "")[:3 if full else 2]]
        return [run_chunk([c], wall, full, seed)[0] for c in codes]

