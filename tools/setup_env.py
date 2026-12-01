"""Set up the Proptimiser checkout on Linux or WSL."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def python_in_venv():
    if VENV.is_symlink():
        raise RuntimeError(f"{VENV} is a symlink; use a checkout with its own .venv")
    python = VENV / "bin" / "python"
    if VENV.exists():
        if not (VENV / "pyvenv.cfg").is_file() or not python.is_file():
            raise RuntimeError(f"{VENV} is not a usable virtual environment; inspect it before removing or replacing it")
    else:
        run(sys.executable, "-m", "venv", str(VENV))
    run(str(python), "-c", "import sys; assert sys.version_info >= (3, 12), 'setup needs Python 3.12 or newer'")
    run(str(python), "-m", "pip", "--version")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="install GUI, JAX, CAD and developer tools")
    args = parser.parse_args()
    if sys.platform != "linux" or sys.version_info < (3, 12):
        raise RuntimeError("This setup command needs Python 3.12 or newer on Linux or WSL.")
    python = python_in_venv()
    run(str(python), "-m", "pip", "install", "-e", ".[gui,dev,cad]" if args.full else ".")
    run(str(python), "-c", "import proptimiser, casadi; print('Proptimiser core imports work')")
    if args.full:
        run(str(python), "-c", "import jax, PySide6, pyvista, OCP; print('JAX, GUI and CAD imports work')")
        print("The GUI needs a working desktop or WSLg; GPU JAX needs a separate platform-specific installation.", flush=True)
    print(f"Proptimiser {'full' if args.full else 'core'} setup complete. Executables are in {python.parent}.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as err:
        print(f"Proptimiser setup failed: {err}", file=sys.stderr)
        sys.exit(1)
