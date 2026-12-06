# -*- mode: python ; coding: utf-8 -*-
"""
사내 규정 검색기 v2.6 - GUI 빌드 Spec (안정화 버전)
빌드: pyinstaller regulation_search_gui.spec --clean
정합성 점검(2026-03-01): config 전체 포함 대신 settings.example.json만 포함
정합성 점검(2026-03-09): optional import hiddenimports 경로 동기화
정합성 점검(2026-07-15): app/rag collect_submodules로 path_validation·hardening 포함

특징:
- GUI 모드 (콘솔 창 없음)
- AI/Vector 검색 포함
- Python encodings 모듈 완전 포함
- PySide6 GUI 지원
- 임베딩 백엔드 (torch/onnx) 지원

예상 크기: 500-800MB (AI 포함)
"""

import os
import sys
from PyInstaller.utils.hooks import collect_submodules, collect_data_files, collect_dynamic_libs

block_cipher = None
project_dir = os.path.dirname(os.path.abspath(SPEC))

# ============================================================================
# 동적 라이브러리 수집
# ============================================================================
torch_binaries = []
try:
    torch_binaries = collect_dynamic_libs('torch')
    print(f"[INFO] torch 라이브러리: {len(torch_binaries)}개")
except Exception as e:
    print(f"[WARNING] torch 수집 실패: {e}")

# PySide6 바이너리
pyside_binaries = []
try:
    pyside_binaries = collect_dynamic_libs('PySide6')
    print(f"[INFO] PySide6 라이브러리: {len(pyside_binaries)}개")
except Exception as e:
    print(f"[WARNING] PySide6 수집 실패: {e}")

all_binaries = torch_binaries + pyside_binaries

# ============================================================================
# fast-anything Rust ports (.fast/lib) - frozen exe support
# ============================================================================
# The app loads verified Rust extensions from `.fast/lib` via a
# `_fast_anything_load()` block in each ported module (dev: path relative to
# __file__; frozen: scripts/pyi_fast_rust_hook.py appends
# sys._MEIPASS/.fast/lib to sys.path). Bundle them here so the frozen exe
# resolves them the same way. Added AFTER the exclusion filters below, so the
# filters can never drop them. FAST_ANYTHING_DISABLE=1 fallback is untouched
# (it lives in the app loader blocks).
fast_lib_dir = os.path.join(project_dir, '.fast', 'lib')
fast_binaries = []
if os.path.isdir(fast_lib_dir):
    for _fn in sorted(os.listdir(fast_lib_dir)):
        if _fn.endswith(('.pyd', '.dll', '.so', '.dylib')):
            fast_binaries.append(
                ('.fast/lib/' + _fn, os.path.join(fast_lib_dir, _fn), 'BINARY'))
    print(f"[INFO] fast-anything Rust ports: {len(fast_binaries)}개")
else:
    print(f"[WARNING] .fast/lib 없음: Rust 포트 없이 빌드됩니다 ({fast_lib_dir})")

# PyInstaller runtime hook (frozen sys._MEIPASS/.fast/lib -> sys.path)
fast_hook_path = os.path.join(project_dir, 'scripts', 'pyi_fast_rust_hook.py')
fast_rust_hook = [fast_hook_path] if os.path.isfile(fast_hook_path) else []
if not fast_rust_hook:
    print(f"[WARNING] Rust 포트 런타임 훅 없음: {fast_hook_path}")

# ============================================================================
# 데이터 파일
# ============================================================================
datas = [
    (os.path.join(project_dir, 'templates'), 'templates'),
    (os.path.join(project_dir, 'static'), 'static'),
]

# config 샘플 파일만 포함 (민감정보/런타임 데이터 제외)
settings_example = os.path.join(project_dir, 'config', 'settings.example.json')
if os.path.exists(settings_example):
    datas.append((settings_example, 'config'))

# models 폴더 (ONNX 모델 포함)
models_dir = os.path.join(project_dir, 'models')
if os.path.exists(models_dir):
    datas.append((models_dir, 'models'))
    print(f"[INFO] models 폴더 포함: {models_dir}")

# PySide6 데이터
try:
    datas += collect_data_files('PySide6')
except Exception:
    pass

# ============================================================================
# Hidden Imports - 포괄적 목록
# ============================================================================
hiddenimports = [
    # === Python 표준 라이브러리 (encodings 오류 방지) ===
    'encodings',
    'encodings.aliases',
    'encodings.ascii',
    'encodings.base64_codec',
    'encodings.big5',
    'encodings.big5hkscs',
    'encodings.charmap',
    'encodings.cp437',
    'encodings.cp949',
    'encodings.cp950',
    'encodings.euc_jp',
    'encodings.euc_kr',
    'encodings.gb2312',
    'encodings.gbk',
    'encodings.hz',
    'encodings.idna',
    'encodings.iso2022_jp',
    'encodings.iso2022_kr',
    'encodings.iso8859_1',
    'encodings.johab',
    'encodings.koi8_r',
    'encodings.latin_1',
    'encodings.mbcs',
    'encodings.palmos',
    'encodings.punycode',
    'encodings.raw_unicode_escape',
    'encodings.rot_13',
    'encodings.shift_jis',
    'encodings.unicode_escape',
    'encodings.utf_16',
    'encodings.utf_16_be',
    'encodings.utf_16_le',
    'encodings.utf_32',
    'encodings.utf_32_be',
    'encodings.utf_32_le',
    'encodings.utf_7',
    'encodings.utf_8',
    'encodings.utf_8_sig',
    'codecs',
    
    # === PySide6 (GUI) ===
    'PySide6',
    'PySide6.QtWidgets',
    'PySide6.QtCore',
    'PySide6.QtGui',
    'shiboken6',
    
    # === Flask 코어 ===
    'flask',
    'flask.json',
    'flask.json.provider',
    'flask_cors',
    'werkzeug',
    'werkzeug.serving',
    'werkzeug.routing',
    'jinja2',
    'jinja2.ext',
    'markupsafe',
    
    # === WSGI 서버 ===
    'waitress',
    'waitress.server',
    
    # === DB & 스레딩 ===
    'sqlite3',
    'threading',
    'queue',
    'concurrent.futures',
    'concurrent.futures',
    'multiprocessing',
    
    # === Compression (v2.6.1) ===
    'flask_compress',
    
    # === 문서 처리 ===
    'docx',
    'docx.shared',
    'pypdf',
    'openpyxl',
    'olefile',
    'lxml',
    'lxml.etree',
    
    # === AI/ML ===
    'torch',
    'sentence_transformers',
    'transformers',
    'huggingface_hub',
    
    # === LangChain ===
    'langchain',
    'langchain_core',
    'langchain_core.documents',
    'langchain_community',
    'langchain_community.embeddings',
    'langchain_community.vectorstores',
    'langchain_text_splitters',
    'langchain_huggingface',
    
    # === FAISS ===
    'faiss',
    
    # === ONNX Runtime ===
    'onnxruntime',
    
    # === 시스템 ===
    'psutil',
    'watchdog',
    'watchdog.observers',
    'watchdog.events',
    'hashlib',
    'json',
    're',
    'pickle',
    'gc',
    'logging',
    
    # === pydantic ===
    'pydantic',
    'pydantic.deprecated.decorator',
]

# app 패키지 전체
hiddenimports += collect_submodules('app')
# === RAG v3 (2026-07) ===
try:
    from PyInstaller.utils.hooks import collect_submodules as _csm
    hiddenimports += _csm('rag')
except Exception:
    pass
for _m in ('httpx', 'langgraph', 'langgraph.graph', 'mcp', 'mcp.server.fastmcp'):
    if _m not in hiddenimports:
        hiddenimports.append(_m)

hiddenimports += collect_submodules('app.routes')
hiddenimports += collect_submodules('app.services')
hiddenimports += collect_submodules('app.services.embeddings_backends')

# encodings 전체 (안전을 위해)
hiddenimports += collect_submodules('encodings')

# ============================================================================
# 제외 목록 (최소화 - 안정성 우선)
# ============================================================================
excludes = [
    # 다른 GUI 프레임워크만 제외
    'tkinter', 'tk', '_tkinter',
    'PyQt5', 'PyQt6', 'PySide2',
    'wx', 'wxPython',
    
    # 불필요한 대형 패키지
    'matplotlib',
    'pandas',
    'scipy',
    'tensorflow',
    'keras',
    
    # 개발 도구
    'IPython',
    'notebook',
    'jupyter',
    'pytest',
]

# ============================================================================
# Analysis
# ============================================================================
a = Analysis(
    ['server_gui.py'],
    pathex=[project_dir],
    binaries=all_binaries,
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

# ============================================================================
# 바이너리 필터링 (보수적 - CUDA만 제외)
# ============================================================================
excluded_binaries = [
    # CUDA/GPU만 제외 (CPU 전용 빌드)
    'cuda', 'cudnn', 'cublas', 'cufft', 'cusparse', 'curand',
    'nvcuda', 'nvrtc', 'nvidia', 'nvjitlink',
    'torch_cuda', 'libtorch_cuda',
    'caffe2_nvrtc',
]

print(f"[INFO] 필터링 전 바이너리: {len(a.binaries)}개")
a.binaries = [
    b for b in a.binaries 
    if not any(ex.lower() in b[0].lower() for ex in excluded_binaries)
]
print(f"[INFO] 필터링 후 바이너리: {len(a.binaries)}개")

# fast-anything Rust ports: exclusion 필터 적용 이후에 추가 (필터에 걸리지 않음)
if fast_binaries:
    a.binaries += fast_binaries
    print(f"[INFO] Rust 포트 바이너리 추가: {len(fast_binaries)}개")

# ============================================================================
# PYZ
# ============================================================================
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=block_cipher
)

# ============================================================================
# EXE - GUI 모드
# ============================================================================
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='사내규정검색기',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,        # strip 비활성화 (안정성)
    upx=False,          # UPX 비활성화 (안정성)
    console=False,      # GUI 모드
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

# ============================================================================
# COLLECT
# ============================================================================
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='사내규정검색기',
)
