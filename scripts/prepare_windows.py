"""Prepare a project-local Jittor 1.3.11.0 for MSVC. Leaves Conda untouched."""
from importlib.metadata import distribution
import gzip
from pathlib import Path
import re
import shutil


def adapt_callbacks(source):
    # MSVC rejects the package's (void (*)(Node*)) &Node::method casts.
    # Use C++17 static adapters, preserving function identity across comparisons.
    tokens = dict(re.findall(r"^#define (x\d+) (\S+)$", source, re.M))
    tokens_inv = {v: k for k, v in tokens.items()}
    def word(name):
        return f"XX{len(name)}(" + ",".join(tokens_inv[c] for c in name) + ")"
    void, node = word("void"), word("Node")
    star = tokens_inv["*"]
    cast = f"({void}({star})({node} {star})){tokens_inv['&']} {node} {tokens_inv['::']}"
    # The generated header inserts whitespace even within macro argument lists.
    parts = re.findall(r"\w+|[(),]", cast)
    pat = r"\s*".join(map(re.escape, parts)) + r"\s*(XX\d+\s*\([x\d,\s]+\))"
    fixed, n = re.subn(pat, r" (&jt_call_node<&Node::\1>) ", source)
    if n != 37:
        raise RuntimeError(f"Unexpected Jittor callback layout ({n})")
    return ('#include "node.h"\n'
            'template<auto F> static void jt_call_node(jittor::Node* n) { (n->*F)(); }\n' + fixed)


def prepare():
    package = distribution("jittor")
    if package.version != "1.3.11.0":
        raise RuntimeError("This Windows shim requires jittor==1.3.11.0")
    target = Path(__file__).resolve().parents[1] / ".runtime" / "win"
    for module in ["jittor", "jittor_utils"]:
        src = Path(package.locate_file(module))
        if src.resolve() == (target / module).resolve():
            raise RuntimeError("Run prepare_windows with the original environment")
        shutil.copytree(src, target / module, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    cache = target / "jittor_utils/__init__.py"
    cache.write_text(cache.read_text("utf8").replace(
        "path = os.path.join(path, *dirs)",
        "path = os.environ.get('JT_PROJECT_CACHE', os.path.join(path, *dirs))"), encoding="utf8")
    data = target / "jittor/utils/data.gz"
    text = gzip.decompress(data.read_bytes()).decode()
    data.write_bytes(gzip.compress(adapt_callbacks(text).encode(), mtime=0))
    # Windows requires dwLength before GlobalMemoryStatusEx. Jittor uses the
    # returned value to determine the number of parallel compilation workers.
    memory = target / "jittor/src/mem/mem_info.cc"
    memory.write_text(memory.read_text("utf8").replace(
        "MEMORYSTATUSEX statex;", "MEMORYSTATUSEX statex{}; statex.dwLength = sizeof(statex);"),
        encoding="utf8")
    # Track bytes actually reserved from CUDA by this process's Jittor pool.
    # Device-wide nvidia-smi usage also includes other processes under WDDM.
    alloc = target / "jittor/src/mem/allocator/cuda_device_allocator.cc"
    source = alloc.read_text("utf8").replace(
        "CudaDeviceAllocator cuda_device_allocator;",
        'CudaDeviceAllocator cuda_device_allocator;\n'
        'DEFINE_FLAG(int64, course_cuda_live, 0, "Current CUDA bytes");\n'
        'DEFINE_FLAG(int64, course_cuda_peak, 0, "Peak CUDA bytes");')
    source = source.replace("checkCudaErrors(cudaMalloc(&ptr, size));",
        "checkCudaErrors(cudaMalloc(&ptr, size));\n"
        "        course_cuda_live += size;\n"
        "        course_cuda_peak = std::max(course_cuda_peak, course_cuda_live);")
    source = source.replace("checkCudaErrors(cudaFree(mem_ptr));",
        "checkCudaErrors(cudaFree(mem_ptr));\n    course_cuda_live -= size;")
    alloc.write_text(source, encoding="utf8")
    print("Prepared", target)


if __name__ == "__main__":
    prepare()
