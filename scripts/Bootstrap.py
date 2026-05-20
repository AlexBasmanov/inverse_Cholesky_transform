# Bootstrap: install missing Python packages

import sys
import subprocess
import importlib
import importlib.util

PKGS = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("scipy", "scipy"),
    ("py-banshee", "py_banshee"),
]

FAT_DEPS = [
    "psutil",
    "tqdm",
    "sympy",
    "filterpy",
    "pybind11",
]

print("Python executable:")
print(sys.executable)

failed = []

for pkg, mod in PKGS:
    if importlib.util.find_spec(mod) is not None:
        print(f"{pkg}: already installed")
        continue

    print(f"\nInstalling {pkg}...")
    p = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    print(p.stdout)

    if p.returncode != 0:
        failed.append(pkg)
        print(f"FAILED: {pkg}")
        break

    importlib.invalidate_caches()

if not failed and importlib.util.find_spec("StatTools") is None:
    print("\nInstalling FluctuationAnalysisTools dependencies...")
    p = subprocess.run(
        [sys.executable, "-m", "pip", "install", *FAT_DEPS],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    print(p.stdout)

    if p.returncode != 0:
        failed.append("FluctuationAnalysisTools dependencies")
        print("FAILED: FluctuationAnalysisTools dependencies")

if not failed and importlib.util.find_spec("StatTools") is None:
    print("\nInstalling FluctuationAnalysisTools without dependencies...")
    p = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "FluctuationAnalysisTools"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    print(p.stdout)

    if p.returncode != 0:
        failed.append("FluctuationAnalysisTools")
        print("FAILED: FluctuationAnalysisTools")

    importlib.invalidate_caches()

if failed:
    print("\nBootstrap failed.")
    print("Failed package:", failed[0])
    print("Look at the pip output above.")
else:
    print("\nBootstrap finished.")
    print("Restart kernel before running Real.ipynb or Synthetics.ipynb.")