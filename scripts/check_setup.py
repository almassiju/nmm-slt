"""Print versions and check that every required package and the model file are usable.

  python scripts/check_setup.py
"""
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ok = True
print(f"Python {platform.python_version()} on {platform.system()}")
if sys.version_info < (3, 9):
    print("  [FAIL] Python 3.9 or newer is required"); ok = False
for mod in ["numpy", "scipy", "torch", "cv2", "mediapipe", "sacrebleu", "matplotlib", "yaml"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok]   {mod} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] {mod}: {e}"); ok = False
try:
    import torch
    dev = "cuda: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only (training will be slow)"
    print(f"  device: {dev}")
except Exception:
    pass
try:
    from mediapipe.tasks.python import vision
    assert hasattr(vision, "HolisticLandmarker")
    print("  [ok]   MediaPipe Tasks HolisticLandmarker available")
except Exception as e:  # noqa: BLE001
    print(f"  [FAIL] MediaPipe HolisticLandmarker not available: {e}"); ok = False
model = Path(__file__).resolve().parent.parent / "models" / "holistic_landmarker.task"
if model.exists():
    print(f"  [ok]   model file {model} ({model.stat().st_size/1e6:.1f} MB)")
    try:
        from nmslt.extract import make_landmarker
        with make_landmarker(str(model)) as _:
            print("  [ok]   landmarker loads")
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] landmarker does not load: {e}"); ok = False
else:
    print("  [todo] model file missing: run  python scripts/download_model.py")
print("\nALL GOOD" if ok else "\nFix the [FAIL] lines above (see README, Troubleshooting).")
