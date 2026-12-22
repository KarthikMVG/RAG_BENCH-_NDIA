#!/usr/bin/env python3
"""
RAG-Bench India: One-Command Launcher.
Detects and frees port 8501, boots Streamlit runtime, opens browser,
and handles graceful shutdown without zombie processes.
"""
import os
import sys
import time
import signal
import subprocess
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
APP_PATH = PROJECT_ROOT / "app.py"
PORT = 8501
URL = f"http://localhost:{PORT}"


def get_python_executable() -> str:
    """Find the Python executable with all project dependencies installed."""
    try:
        import sentence_transformers
        return sys.executable
    except ImportError:
        pass

    candidates = [
        Path(sys.executable),
        Path.home() / "miniconda3" / "bin" / "python",
        Path.home() / "anaconda3" / "bin" / "python",
        PROJECT_ROOT / ".venv" / "bin" / "python",
        PROJECT_ROOT / "venv" / "bin" / "python",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return str(c)

    return sys.executable


def free_port(port: int = PORT) -> None:
    """Detect and terminate any process listening on the target port."""
    print(f"[*] Auditing port {port} for stale processes...")
    try:
        res = subprocess.run(
            ["lsof", "-ti", f":{port}"],
            capture_output=True,
            text=True,
            check=False,
        )
        pids = [p.strip() for p in res.stdout.splitlines() if p.strip()]
        if pids:
            print(f"[!] Found {len(pids)} process(es) holding port {port}: {', '.join(pids)}. Terminating...")
            for pid in pids:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except Exception as e:
                    print(f"    Failed to kill PID {pid}: {e}")
            time.sleep(1.0)
            print(f"[+] Port {port} freed successfully.")
        else:
            print(f"[+] Port {port} is clear.")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[!] Port audit note: {e}")


def launch_server() -> None:
    """Launch Streamlit server and open browser."""
    free_port(PORT)

    python_bin = get_python_executable()
    print(f"[*] Using Python Runtime: {python_bin}")

    cmd = [
        python_bin,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        f"--server.port={PORT}",
        "--server.headless=true",
        "--server.enableXsrfProtection=false",
        "--server.enableCORS=false",
    ]

    print("\n=======================================================")
    print(f"Launching RAG-Bench India on {URL}")
    print("=======================================================")
    print(f"Interpreter: {python_bin}\n")

    proc = subprocess.Popen(cmd)
    time.sleep(2.0)

    print(f"[*] Opening browser to {URL}...")
    try:
        webbrowser.open(URL)
    except Exception as e:
        print(f"Note: Could not open browser automatically: {e}")

    print("\n[+] System is running. Press Ctrl+C at any time to shut down cleanly.\n")

    def signal_handler(signum, frame):
        print("\n[*] Received shutdown signal. Terminating Streamlit server...")
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            proc.kill()
        free_port(PORT)
        print("[+] Clean shutdown complete.")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        proc.wait()
    except KeyboardInterrupt:
        signal_handler(signal.SIGINT, None)


if __name__ == "__main__":
    target_py = get_python_executable()
    if target_py != sys.executable and Path(target_py).exists():
        # Re-exec under target python so everything in launch.py runs with full environment
        os.execv(target_py, [target_py] + sys.argv)
    launch_server()
