"""Generate all numerical panels. Figure 5 uses the bundled supercomputer data."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    for number in range(1, 10):
        subprocess.run([sys.executable, str(HERE / f"figure_{number:02d}.py")], check=True)
