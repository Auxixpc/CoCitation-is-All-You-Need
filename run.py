"""Run the project from its root with the Python environment described in README."""
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
# Keep checkpoints and local measurements outside the tracked source files.
os.environ.setdefault("GRAPH_RESULTS", str(ROOT / "runs" / "training"))
DLLS = []


def wait_for_existing(dataset):
    """Join an existing worker before importing CUDA, avoiding duplicate models."""
    import errno
    import time
    folder = Path(os.environ.get("GRAPH_RESULTS", ROOT / "runs" / "training")) / "fresh/CRAFT" / dataset
    lock = folder / "run.lock"
    if not lock.is_file():
        return False
    while not (folder / "metrics.json").exists():
        with lock.open("a+b") as guard:
            guard.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
            else:
                return False
        time.sleep(15)
    return True


def windows_setup():
    if os.name != "nt":
        return
    runtime = ROOT / ".runtime"
    if (runtime / "win/jittor").is_dir():
        sys.path.insert(0, str(runtime / "win"))
        os.environ["JT_PROJECT_CACHE"] = str(runtime / "jt1311")
    tmp = runtime / "temp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMP=str(tmp), TEMP=str(tmp), use_mkl="0", use_cutt="0",
                      use_cutlass="0", use_nccl="0", conv_opt="1")
    os.environ.setdefault("use_parallel_op_compiler", "4")
    os.environ.setdefault("sync_run", "0")
    jt_home = Path.home() / ".cache/jittor"
    nvcc = jt_home / "jtcuda/cuda11.2_cudnn8_win/bin/nvcc.exe"
    if nvcc.is_file():
        os.environ.setdefault("nvcc_path", str(nvcc))
    vc = jt_home / "msvc/VC"
    sdk = vc.parent / "win10_kits"
    cl = vc / "_/_/_/_/_/bin"
    if (cl / "cl.exe").is_file():
        os.environ["INCLUDE"] = os.pathsep.join(map(str, [
            vc / "include", sdk / "include/ucrt", sdk / "include/shared", sdk / "include/um"]))
        os.environ["LIB"] = os.pathsep.join(map(str, [
            vc / "lib", sdk / "lib/um/x64", sdk / "lib/ucrt/x64"]))
    site = Path(sys.prefix) / "Lib/site-packages"
    for folder in [cl, site / "sklearn/.libs", site / "pywin32_system32",
                   Path(os.environ.get("nvcc_path", str(nvcc))).parent]:
        if folder.is_absolute() and folder.is_dir():
            DLLS.append(os.add_dll_directory(str(folder)))
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("EdgeBank", "CoCitationMemory", "CoCitationCount"):
        from evaluate import main
        main()
        sys.exit(0)
    windows_setup()
    if len(sys.argv) > 1 and sys.argv[1] == "CoCRAFT":
        import runpy
        del sys.argv[1]
        module = "scratch" if "--scratch" in sys.argv else "experiment"
        runpy.run_module("Models.CoCRAFT." + module, run_name="__main__")
    elif len(sys.argv) > 1 and sys.argv[1] == "CRAFT":
        import runpy
        if (len(sys.argv) == 3 and sys.argv[2] in ("Taobao", "Yelp", "YouTube", "Patent")
                and wait_for_existing(sys.argv[2])):
            print("Worker output exists for", sys.argv[2])
            sys.exit(0)
        del sys.argv[1]
        runpy.run_module("Models.CRAFT.experiment", run_name="__main__")
    else:
        raise SystemExit("Usage: python run.py {CRAFT,CoCRAFT,EdgeBank,CoCitationMemory,CoCitationCount} DATASET")
