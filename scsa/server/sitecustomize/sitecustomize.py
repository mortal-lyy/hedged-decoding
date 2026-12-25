# Auto-imported by every Python interpreter whose PYTHONPATH contains this directory (see server/env.sh).
# Installs the Windows->Linux path translation so the scripts authored on Windows run unchanged.
try:
    import scsa_paths
    scsa_paths.install()
except Exception as e:  # never break interpreter start-up
    import sys
    print(f"[sitecustomize] scsa_paths not installed: {e}", file=sys.stderr)
