# -*- coding: utf-8 -*-
"""Path portability layer: lets the Windows-authored scripts run unchanged on a Linux server.

The scripts in this directory hard-code Windows locations (D:\\scsa_work\\..., C:\\Users\\user\\scsa) in about
150 places, and build child paths with backslashes (f"{R}\\x.pkl", R + r"\\reader_*.json"). Instead of editing
every file, this module translates such paths at the file-system boundary.

Activation (server/env.sh does this):
    export SCSA_WORK=/data/scsa_work        # replaces D:\\scsa_work
    export SCSA_CODE=/data/scsa             # replaces C:\\Users\\user\\scsa
    export PYTHONPATH=$SCSA_CODE/server/sitecustomize:$SCSA_CODE:$PYTHONPATH
server/sitecustomize/sitecustomize.py imports this module and calls install() in every interpreter
(including multiprocessing workers and subprocess children).

On Windows, or when SCSA_WORK is unset, install() is a no-op, so local runs are unaffected.

Self-test (pure string logic, runs on any OS):  python scsa_paths.py
"""
import os
import re

_WIN_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_installed = False


def _roots():
    work = os.environ.get("SCSA_WORK", "")
    code = os.environ.get("SCSA_CODE", "")
    extra = os.environ.get("SCSA_PATH_MAP", "")  # optional "WINPREFIX=>/linux/prefix;..." pairs
    table = []
    if work:
        table.append((r"d:\scsa_work", work.rstrip("/")))
    if code:
        table.append((r"c:\users\user\scsa", code.rstrip("/")))
    for pair in filter(None, extra.split(";")):
        if "=>" in pair:
            w, l = pair.split("=>", 1)
            table.append((w.strip().lower().replace("/", "\\").rstrip("\\"), l.strip().rstrip("/")))
    table.sort(key=lambda x: -len(x[0]))  # longest prefix first
    return table


def translate(p, table=None):
    """Map a Windows path under a known root to its Linux location; leave anything else untouched.

    Only strings that start with a drive letter are rewritten, so prompts, regexes and "\\n" joins are safe.
    A path already translated (starts with a Linux root) that still carries backslash separators, as produced
    by f"{R}\\name" after R was translated, is normalised too.
    """
    if not isinstance(p, str) or not p:
        return p
    table = _roots() if table is None else table
    if _WIN_DRIVE.match(p):
        norm = p.replace("/", "\\")
        low = norm.lower()
        for w, l in table:
            if low == w or low.startswith(w + "\\"):
                return l + norm[len(w):].replace("\\", "/")
        return p
    if "\\" in p:
        for _, l in table:
            if p == l or p.startswith(l + "/") or p.startswith(l + "\\"):
                return p.replace("\\", "/")
    return p


def _wrap_first_arg(fn):
    def inner(path, *a, **k):
        return fn(translate(path) if isinstance(path, str) else path, *a, **k)
    inner.__name__ = getattr(fn, "__name__", "wrapped"); inner.__doc__ = getattr(fn, "__doc__", None)
    inner.__wrapped__ = fn
    return inner


def _wrap_two_args(fn):
    def inner(a, b, *rest, **k):
        return fn(translate(a) if isinstance(a, str) else a, translate(b) if isinstance(b, str) else b, *rest, **k)
    inner.__name__ = getattr(fn, "__name__", "wrapped"); inner.__wrapped__ = fn
    return inner


def install(force=False):
    """Patch the path-consuming entry points used by the scripts. Idempotent."""
    global _installed
    if _installed:
        return True
    if os.name == "nt" and not force:
        return False
    if not _roots():
        return False
    import builtins, glob, io, shutil

    builtins.open = _wrap_first_arg(builtins.open)
    io.open = builtins.open
    for name in ("exists", "isfile", "isdir", "getsize", "getmtime", "abspath", "realpath"):
        setattr(os.path, name, _wrap_first_arg(getattr(os.path, name)))
    for name in ("makedirs", "mkdir", "remove", "unlink", "listdir", "stat", "scandir", "rmdir", "chdir"):
        setattr(os, name, _wrap_first_arg(getattr(os, name)))
    for name in ("replace", "rename"):
        setattr(os, name, _wrap_two_args(getattr(os, name)))
    for name in ("copy", "copy2", "copyfile", "copytree", "move"):
        setattr(shutil, name, _wrap_two_args(getattr(shutil, name)))
    shutil.rmtree = _wrap_first_arg(shutil.rmtree)

    _join = os.path.join
    def join(a, *rest):
        return translate(_join(translate(a) if isinstance(a, str) else a, *rest))
    os.path.join = join

    _basename, _dirname = os.path.basename, os.path.dirname
    os.path.basename = lambda p: _basename(translate(p).replace("\\", "/") if isinstance(p, str) else p)
    os.path.dirname = lambda p: _dirname(translate(p) if isinstance(p, str) else p)

    _glob, _iglob = glob.glob, glob.iglob
    glob.glob = lambda pattern, *a, **k: _glob(translate(pattern), *a, **k)
    glob.iglob = lambda pattern, *a, **k: _iglob(translate(pattern), *a, **k)

    # sys.path entries and argv written with Windows roots (sys.path.insert(0, r"C:\Users\user\scsa"))
    import sys
    class _PathList(list):
        def insert(self, i, p):
            super().insert(i, translate(p))
        def append(self, p):
            super().append(translate(p))
    sys.path = _PathList(translate(p) for p in sys.path)
    sys.argv = [translate(a) for a in sys.argv]

    # subprocess: scripts launch children with PY = r"C:\...\python.exe" and cwd=r"C:\Users\user\scsa"
    import subprocess
    _Popen_init = subprocess.Popen.__init__
    def popen_init(self, args, *a, **k):
        if isinstance(args, (list, tuple)):
            args = [translate(x) if isinstance(x, str) else x for x in args]
            if args and isinstance(args[0], str) and args[0].lower().replace("/", "\\").endswith("python.exe"):
                args[0] = sys.executable
        if isinstance(k.get("cwd"), str):
            k["cwd"] = translate(k["cwd"])
        return _Popen_init(self, args, *a, **k)
    subprocess.Popen.__init__ = popen_init

    # importlib file loader (retriever.py imports the official SubgraphRAG class by absolute path)
    import importlib.util
    _spec = importlib.util.spec_from_file_location
    def spec_from_file_location(name, location=None, *a, **k):
        return _spec(name, translate(location) if isinstance(location, str) else location, *a, **k)
    importlib.util.spec_from_file_location = spec_from_file_location

    # Libraries whose savers/loaders hand the path string to native code (bypassing builtins.open) are patched
    # right after their first import. torch.save uses a C++ zip writer; pyarrow opens files natively.
    def _patch_torch(mod):
        if getattr(mod, "_scsa_patched", False) or not hasattr(mod, "save"):
            return
        _save, _load = mod.save, mod.load
        def save(obj, f, *a, **k):
            return _save(obj, translate(f) if isinstance(f, str) else f, *a, **k)
        def load(f, *a, **k):
            return _load(translate(f) if isinstance(f, str) else f, *a, **k)
        mod.save, mod.load, mod._scsa_patched = save, load, True

    def _patch_pq(mod):
        if getattr(mod, "_scsa_patched", False) or not hasattr(mod, "read_table"):
            return
        for name in ("read_table", "ParquetFile", "write_table"):
            if hasattr(mod, name) and name != "write_table":
                setattr(mod, name, _wrap_first_arg(getattr(mod, name)))
        mod._scsa_patched = True

    hooks = {"torch": _patch_torch, "pyarrow.parquet": _patch_pq}
    _import = builtins.__import__
    def __import__(name, globals=None, locals=None, fromlist=(), level=0):
        mod = _import(name, globals, locals, fromlist, level)
        if hooks and level == 0:
            for key in [k for k in hooks if name == k or name.startswith(k + ".") or k.startswith(name + ".")]:
                target = sys.modules.get(key)
                if target is not None and (key != "torch" or hasattr(target, "save")):
                    try:
                        hooks.pop(key)(target)
                    except Exception:
                        pass
        return mod
    builtins.__import__ = __import__

    _installed = True
    return True


def _selftest():
    t = [(r"d:\scsa_work", "/data/scsa_work"), (r"c:\users\user\scsa", "/data/scsa")]
    cases = [
        (r"D:\scsa_work\runs", "/data/scsa_work/runs"),
        (r"D:\scsa_work\runs\lhd\sel_lhdL_s42.pkl", "/data/scsa_work/runs/lhd/sel_lhdL_s42.pkl"),
        ("D:\\scsa_work\\data\\proc\\test.pkl", "/data/scsa_work/data/proc/test.pkl"),
        ("D:/scsa_work/data/emb_gte", "/data/scsa_work/data/emb_gte"),
        (r"d:\SCSA_WORK\runs\Ext\A.json", "/data/scsa_work/runs/Ext/A.json"),
        (r"C:\Users\user\scsa", "/data/scsa"),
        (r"C:\Users\user\scsa\lhd_build.py", "/data/scsa/lhd_build.py"),
        # child built after the root was already translated: f"{R}\\x", R + r"\reader_*.json"
        ("/data/scsa_work/runs\\readerD_star_50_r1.json", "/data/scsa_work/runs/readerD_star_50_r1.json"),
        ("/data/scsa_work/runs\\lhd\\sel.pkl", "/data/scsa_work/runs/lhd/sel.pkl"),
        (r"/data/scsa_work/runs\reader_*.json", "/data/scsa_work/runs/reader_*.json"),
        # os.path.join on Linux of a Windows root and a child
        ("D:\\scsa_work\\runs/lhd/x.pt", "/data/scsa_work/runs/lhd/x.pt"),
        # must stay untouched
        ("Question: a\nKnowledge Triplets: b", "Question: a\nKnowledge Triplets: b"),
        (r"^readerD_(\w+)_(\d+)_s(\d+)\.json$", r"^readerD_(\w+)_(\d+)_s(\d+)\.json$"),
        ("/tmp/other\\file", "/tmp/other\\file"),
        (r"E:\elsewhere\x", r"E:\elsewhere\x"),
        (r"D:\scsa_work_other\x", r"D:\scsa_work_other\x"),
        ("relative/path.pkl", "relative/path.pkl"),
        ("", ""),
    ]
    bad = 0
    for src, want in cases:
        got = translate(src, t)
        ok = got == want
        bad += not ok
        print(("ok  " if ok else "FAIL"), repr(src), "->", repr(got), "" if ok else f"(want {want!r})")
    print("non-string passthrough:", translate(3, t) == 3 and translate(None, t) is None)
    print("FAILED" if bad else "all translate cases pass", f"({len(cases) - bad}/{len(cases)})")
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if _selftest() else 0)
