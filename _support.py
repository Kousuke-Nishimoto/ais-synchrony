"""Fixed paths and PDF rendering shared by the figure scripts."""
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / "outputs"
DATA = HERE / "data"
FIGURE_05_WINDOW_MS = (900, 1000)

os.environ["NEURON_NOGUI"] = "1"
os.environ.pop("DISPLAY", None)
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ais-synchrony-matplotlib"))


def require_neuron():
    if version("neuron") != "8.2.7":
        raise RuntimeError("Install the NEURON 8.2.7 version in requirements.txt.")


def output_directory(number):
    path = OUTPUT_ROOT / f"figure_{number:02d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def use_latex_for_math(fig):
    from matplotlib.text import Text
    for text in fig.findobj(match=Text):
        value = text.get_text().replace(
            r"\mathrm{\mu m}", r"\mathrm{\mbox{\fontfamily{lmr}\selectfont\textmu}m}")
        text.set_text(value)
        if value.count("$") >= 2:
            text.set_usetex(True)


def save_figure(fig, path):
    from matplotlib import rc_context

    use_latex_for_math(fig)

    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(path)
