"""Shared figure style. Figures go to figures/ (not tracked), and the two shown in the README
are also written, at lower resolution, to docs/. Both paths are relative to the repository
root, so the scripts can be run from any directory."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"
DOCS_DIR = REPO_ROOT / "docs"

# Colours mark the method. The two numerical routes use Okabe-Ito blue and vermillion, which
# stay distinct under colour-vision deficiency, and analytic references use near-black.
C_FP = "#0072b2"  # finite-volume Fokker-Planck routes
C_SDE = "#d55e00"  # Langevin particle ensembles
C_EXACT = "#1a1a1a"  # analytic references (quadrature, slow mode, PMF)
C_BEAM = "#e69f00"  # trap-region outline

INK = "#1a1a1a"
SECONDARY = "#4d4d4d"
GRID = "#e7e6e2"
BASELINE = "#bdbcb5"
# Single-hue blue ramp (light to dark) for time snapshots and density maps
SEQ = ["#e8f0f8", "#c3ddf0", "#93c1e3", "#5fa2d3", "#2f82bf", "#1a63a0", "#0d4577", "#062f52"]


def setup_figures():
    """Select the Agg backend, apply the house style and return pyplot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.edgecolor": SECONDARY,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.labelsize": 11,
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.grid": True,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "legend.handlelength": 1.7,
            "legend.borderaxespad": 0.4,
            "lines.linewidth": 1.9,
            "lines.solid_capstyle": "round",
            "text.color": INK,
        }
    )
    return plt


def seq_cmap():
    """Sequential blue colormap built from SEQ (for density maps)."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seq_blue", SEQ)


def save_fig(fig, name, readme=False):
    """Save a figure into figures/ and close it. readme=True also writes a 150 dpi copy
    into docs/, which is tracked and used by the README."""
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path)
    print(f"  saved {path.relative_to(REPO_ROOT)}", flush=True)
    if readme:
        doc_path = DOCS_DIR / name
        fig.savefig(doc_path, dpi=150)
        print(f"  saved {doc_path.relative_to(REPO_ROOT)}", flush=True)
    plt.close(fig)
