"""Collect all 610 supercomputer trials and draw Figure 5 in recomputed/."""
from figure_05 import generate_figure
from _support import output_directory


def main():
    root = output_directory(5)
    generate_figure(root / "trials", root / "recomputed")


if __name__ == "__main__":
    main()
