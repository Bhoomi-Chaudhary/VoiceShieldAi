"""
launcher.py  —  Entry point for the PyInstaller bundle.
"""

import sys
import os
import threading
import webbrowser
import time
import traceback


def resource_path(relative_path: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)


def open_browser():
    time.sleep(5)
    webbrowser.open("http://localhost:8501")


def main():
    try:
        src_path    = resource_path("src")
        bundle_root = resource_path(".")

        # ── 1. Path setup ────────────────────────────────────────────────────
        for p in (bundle_root, src_path):
            if p not in sys.path:
                sys.path.insert(0, p)

        # ── 2. Fix: Streamlit tries to write config to its source tree ───────
        #    Redirect config + cache dirs to a writable user folder
        app_data = os.environ.get("APPDATA") or os.path.expanduser("~")
        streamlit_home = os.path.join(app_data, "VoiceShield", "streamlit")
        os.makedirs(streamlit_home, exist_ok=True)
        os.environ["STREAMLIT_HOME"]            = streamlit_home
        os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

        # ── 3. Fix: tornado / asyncio "Event loop closed" on Windows ─────────
        if sys.platform == "win32":
            import asyncio
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

        # ── 4. Fix: matplotlib tries to write to a read-only cache ───────────
        mpl_cache = os.path.join(app_data, "VoiceShield", "mpl_cache")
        os.makedirs(mpl_cache, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = mpl_cache

        # ── 5. Fix: numba (used by librosa) writes cache to read-only path ───
        numba_cache = os.path.join(app_data, "VoiceShield", "numba_cache")
        os.makedirs(numba_cache, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = numba_cache

        # ── 6. Fix: soundfile / sounddevice look for libsndfile in wrong place
        os.environ["PATH"] = bundle_root + os.pathsep + os.environ.get("PATH", "")

        app_path = resource_path("app.py")

        print("=== VoiceShield Starting ===")
        print(f"Bundle root  : {bundle_root}")
        print(f"src path     : {src_path}")
        print(f"app.py path  : {app_path}")
        print(f"app exists   : {os.path.exists(app_path)}")
        print(f"Streamlit home: {streamlit_home}")
        print()

        if not os.path.exists(app_path):
            raise FileNotFoundError(f"app.py not found at: {app_path}")

        threading.Thread(target=open_browser, daemon=True).start()

        from streamlit.web import cli as st_cli

        sys.argv = [
            "streamlit",
            "run",
            app_path,
            "--server.port=8501",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
            "--server.fileWatcherType=none",    # no hot-reload inside exe
            "--global.developmentMode=false",   # fixes port conflict
            "--logger.level=warning",           # reduce console noise
        ]

        print("Starting Streamlit server...")
        st_cli.main()

    except Exception:
        print("\n=== ERROR ===")
        traceback.print_exc()
        print("\nPress Enter to close...")
        input()


if __name__ == "__main__":
    main()
