# -*- mode: python ; coding: utf-8 -*-
"""
Internal Regulations Finder - lite console build

Build:
    pyinstaller regulation_search_lite.spec

Consistency notes:
    2026-03-16 - explicit parser hiddenimports added for HWP/HWPX extraction path
"""

import sys
import os

block_cipher = None
project_dir = os.path.dirname(os.path.abspath(SPEC))

datas = [
    (os.path.join(project_dir, "templates"), "templates"),
    (os.path.join(project_dir, "static"), "static"),
]

settings_example = os.path.join(project_dir, "config", "settings.example.json")
if os.path.exists(settings_example):
    datas.append((settings_example, "config"))

# ============================================================================
# fast-anything Rust ports (.fast/lib) - frozen exe support
# ============================================================================
# The app loads verified Rust extensions from `.fast/lib` via a
# `_fast_anything_load()` block in each ported module (dev: path relative to
# __file__; frozen: scripts/pyi_fast_rust_hook.py appends
# sys._MEIPASS/.fast/lib to sys.path). Bundle them here so the frozen exe
# resolves them the same way. Appended to a.binaries AFTER the exclusion
# filters below, so the filters can never drop them.
# FAST_ANYTHING_DISABLE=1 fallback is untouched (lives in app loader blocks).
fast_lib_dir = os.path.join(project_dir, ".fast", "lib")
fast_binaries = []
if os.path.isdir(fast_lib_dir):
    for _fn in sorted(os.listdir(fast_lib_dir)):
        if _fn.endswith((".pyd", ".dll", ".so", ".dylib")):
            fast_binaries.append(
                (".fast/lib/" + _fn, os.path.join(fast_lib_dir, _fn), "BINARY"))
    print(f"[INFO] fast-anything Rust ports: {len(fast_binaries)}개")
else:
    print(f"[WARNING] .fast/lib 없음: Rust 포트 없이 빌드됩니다 ({fast_lib_dir})")

# PyInstaller runtime hook (frozen sys._MEIPASS/.fast/lib -> sys.path)
fast_hook_path = os.path.join(project_dir, "scripts", "pyi_fast_rust_hook.py")
fast_rust_hook = [fast_hook_path] if os.path.isfile(fast_hook_path) else []
if not fast_rust_hook:
    print(f"[WARNING] Rust 포트 런타임 훅 없음: {fast_hook_path}")

hiddenimports = [
    "flask",
    "flask.json",
    "flask.json.provider",
    "flask_cors",
    "flask_compress",
    "werkzeug",
    "werkzeug.serving",
    "jinja2",
    "markupsafe",
    "waitress",
    "waitress.server",
    "sqlite3",
    "threading",
    "queue",
    "concurrent.futures",
    "docx",
    "pypdf",
    "openpyxl",
    "olefile",
    "lxml",
    "lxml.etree",
    "psutil",
    "encodings.utf_8",
    "encodings.cp949",
    "encodings.euc_kr",
    "app",
    "app.config",
    "app.utils",
    "app.routes",
    "app.routes.main_routes",
    "app.routes.api_search",
    "app.routes.api_files",
    "app.routes.api_system",
    "app.services",
    "app.services.search",
    "app.services.document",
    "app.services.db",
    "app.services.parsers",
    "app.services.parsers.hwp_adapter",
    "app.services.parsers.hwpx_adapter",
    "app.services.parsers.hwp_models",
    "app.services.files",
    "app.services.files.path_resolver",
    "app.services.files.path_validation",
    "app.services.files.delete_policy",
    "app.services.files.lock",
    "app.services.files.preview_service",
    "app.services.settings_store",
    "app.auth",
    "app.routes.api_tags",
    "app.routes.api_revisions",
    "app.routes.files_request",
    "app.services.search.index",
]

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "keras",
    "tensorboard",
    "transformers",
    "huggingface_hub",
    "sentence_transformers",
    "langchain",
    "langchain_core",
    "langchain_community",
    "langchain_text_splitters",
    "langchain_huggingface",
    "faiss",
    "faiss_cpu",
    "accelerate",
    "safetensors",
    "tokenizers",
    "optimum",
    "onnx",
    "onnxruntime",
    "tkinter",
    "tk",
    "_tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "wxPython",
    "matplotlib",
    "pandas",
    "scipy",
    "seaborn",
    "plotly",
    "bokeh",
    "numpy.testing",
    "IPython",
    "notebook",
    "jupyter",
    "pytest",
    "unittest",
    "cv2",
    "opencv",
    "PIL.ImageTk",
    "pytesseract",
    "pdf2image",
    "imageio",
    "moviepy",
    "scrapy",
    "selenium",
    "requests_html",
    "email.test",
    "test",
    "tests",
    "lib2to3",
    "sympy",
    "numba",
    "numexpr",
]

a = Analysis(
    ["run.py"],
    pathex=[project_dir],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=fast_rust_hook,
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Python 3.15 abi3t: cryptography _rust.pyd links python3t.dll
# (<prefix>\abi3t-compat), which PyInstaller does not auto-collect.
# Without it the frozen exe dies with "DLL load failed while importing _rust".
_py3t_dll = os.path.join(sys.base_prefix, 'abi3t-compat', 'python3t.dll')
_py3t_dest = 'python3t.dll'
if os.path.isfile(_py3t_dll) and not any(
        (b[0] or '').lower() == _py3t_dest for b in a.binaries):
    a.binaries.append((_py3t_dest, _py3t_dll, 'BINARY'))

excluded_binaries = [
    "torch",
    "libtorch",
    "c10",
    "caffe2",
    "torch_cpu",
    "torch_cuda",
    "libc10",
    "libc10_cuda",
    "libshm",
    "libnvfuser",
    "fbgemm",
    "asmjit",
    "dnnl",
    "ideep",
    "cuda",
    "cudnn",
    "cublas",
    "cufft",
    "cusparse",
    "curand",
    "nvcuda",
    "nvrtc",
    "nvidia",
    "nvjitlink",
    "cudart",
    "cublaslt",
    "cusolver",
    "mkl_",
    "mkl-",
    "libmkl",
    "libiomp",
    "libiomk",
    "svml",
    "libimalloc",
    "tbb",
    "libtbb",
    # NumPy 2.x 실행에 필수이므로 OpenBLAS는 유지 (제거 시 _multiarray_umath 로드 실패)
    # "openblas",
    # "libopenblas",
    "qt5",
    "qt6",
    "pyqt",
    "pyside",
    "libqt",
    "Qt5",
    "Qt6",
    "tensorflow",
    "libtensorflow",
    "opencv",
    "cv2",
    "libopencv",
    "llvm",
    "clang",
    "libllvm",
    "libclang",
    "transformers",
    "tokenizers",
    "sentencepiece",
    "triton",
    "nvtx",
    "magma",
    ".pdb",
    "_d.dll",
    "_d.pyd",
]
a.binaries = [b for b in a.binaries if not any(token in b[0].lower() for token in excluded_binaries)]

# fast-anything Rust ports: exclusion 필터 적용 이후에 추가 (필터에 걸리지 않음)
if fast_binaries:
    a.binaries += fast_binaries
    print(f"[INFO] Rust 포트 바이너리 추가: {len(fast_binaries)}개")

excluded_datas = [
    "tcl",
    "tk",
    "matplotlib",
    "mpl-data",
    "torch",
    "transformers",
    "huggingface",
    "sentence_transformers",
    "faiss",
    "share/jupyter",
    "share/doc",
    "include/",
    ".dist-info",
    "__pycache__",
    "tests/",
    "test/",
]
a.datas = [d for d in a.datas if not any(token in d[0].lower() for token in excluded_datas)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="사내규정검색기",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[
        "vcruntime140.dll",
        "python3*.dll",
        "msvcp*.dll",
        "api-ms-*.dll",
        "ucrtbase.dll",
    ],
    name="사내규정검색기",
)
