"""Download the free MediaPipe Holistic Landmarker model (Apache 2.0) to models/.

  python scripts/download_model.py

If your network blocks the download, open the URL below in a browser, save the file as
models/holistic_landmarker.task, and continue.
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
       "holistic_landmarker/float16/latest/holistic_landmarker.task")


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "models" / "holistic_landmarker.task"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_size > 1_000_000:
        print(f"already present: {out}")
        return
    print(f"downloading {URL}")
    urlretrieve(URL, out)
    print(f"saved {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
