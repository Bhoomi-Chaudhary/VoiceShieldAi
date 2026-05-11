# voiceshield.spec
# Run with: python -m PyInstaller voiceshield.spec

import sys ; sys.setrecursionlimit(sys.getrecursionlimit() * 5)
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

block_cipher = None

datas = []

# ── Streamlit & UI libs ───────────────────────────────────────────────────────
datas += collect_data_files("streamlit")
datas += collect_data_files("altair")
datas += collect_data_files("sklearn")

# ── Package metadata (importlib.metadata.version() calls) ────────────────────
for pkg in [
    "streamlit", "requests", "numpy", "packaging", "pydeck",
    "altair", "pandas", "Pillow", "scipy", "click", "toml",
    "tornado", "protobuf", "pyarrow", "watchdog", "gitpython",
]:
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass   # skip if package not installed

# ── Your app files ────────────────────────────────────────────────────────────
datas += [("app.py", ".")]
datas += [("src",    "src")]   # includes all .py and .wav files inside src/
datas += [("outputs", "outputs")]  # model + profile files

# Root-level temp.wav
import os
if os.path.exists("temp.wav"):
    datas += [("temp.wav", ".")]

# Model weight files — root level and inside src/
import glob
for ext in ["*.h5", "*.keras", "*.pt", "*.pth", "*.pkl",
            "*.tflite", "*.onnx", "*.npy", "*.json"]:
    for f in glob.glob(ext):
        datas.append((f, "."))
    for f in glob.glob(os.path.join("src", ext)):
        datas.append((f, "src"))

a = Analysis(
    ["launcher.py"],
    pathex=[".", "src"],
    binaries=collect_dynamic_libs("sounddevice"),
    datas=datas,
    hiddenimports=[
        # Streamlit internals
        "streamlit",
        "streamlit.web.cli",
        "streamlit.runtime.scriptrunner.magic_funcs",
        "streamlit.components.v1",
        # Audio
        "sounddevice",
        "soundfile",
        "scipy.io.wavfile",
        "scipy.signal",
        # ML / data
        "numpy",
        "pandas",
        "sklearn",
        "sklearn.utils._cython_blas",
        "sklearn.neighbors._partition_nodes",
        "sklearn.tree._utils",
        # Networking
        "requests",
        "urllib3",
        "certifi",
        # UI
        "altair",
        "pydeck",
        "PIL",
        "PIL.Image",
        # Async (Windows fix)
        "asyncio",
        "asyncio.selector_events",
        # Your src/ modules
        "distress",
        "model",
        "alert",
        "realtime",
        "preprocess",
        "evaluate",
        "onboarding",
        "sort_dataset",
        "test_distress",
        "test",
        "train",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "matplotlib",   # exclude if not used — saves ~30MB
        "tkinter",
        "PyQt5",
        "PyQt6",
        "IPython",
        "jupyter",
        "notebook",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VoiceShield",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,   # keep True until fully working, then set False
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="VoiceShield",
)
