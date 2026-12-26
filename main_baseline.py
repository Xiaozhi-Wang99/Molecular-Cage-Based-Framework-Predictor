import os
import sys
from pathlib import Path

if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.prefix) / "Library/bin") + os.pathsep + os.environ["PATH"]

from utils_baseline import baseline, load_baseline, run

if __name__ == "__main__":
    input_file = None

    if input_file is not None:
        sys.argv.extend(["--input", input_file])

    run(["PLSDA", "RF", "DNN", "KNN"],load_baseline, baseline,"baseline")