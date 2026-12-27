#!/usr/bin/env bash
# Install viz.py's Python dependencies for Ubuntu 24.04's system python3.
# Almost everything comes from apt. Ubuntu doesn't package contextily (map
# tiles), its dependency mercantile, or pycrate (fallback SIB1 decode), so
# those are pip-installed for this user with --no-deps: their dependencies
# all come from apt, so pip never replaces the apt numpy/matplotlib.
set -euo pipefail

sudo apt-get update
sudo apt-get install -y \
    python3-numpy python3-pandas python3-matplotlib \
    python3-scipy python3-sklearn \
    python3-pyqt5 python3-pyqt5.qtwebengine \
    python3-requests \
    python3-xyzservices python3-geopy python3-rasterio python3-pil \
    python3-joblib python3-click \
    python3-pip

# Ubuntu marks the system python "externally managed"; --break-system-packages
# allows a --user install (into ~/.local, not /usr).
pip3 install --user --break-system-packages --no-deps contextily mercantile pycrate

python3 - <<'PY'
import importlib
mods = ["numpy", "pandas", "matplotlib", "scipy", "sklearn", "requests",
        "PyQt5.QtWidgets", "PyQt5.QtWebEngineWidgets",
        "contextily", "xyzservices", "pycrate_asn1dir"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {e}")
print("\n".join(["missing:"] + bad) if bad else "all dependencies import OK")
PY
