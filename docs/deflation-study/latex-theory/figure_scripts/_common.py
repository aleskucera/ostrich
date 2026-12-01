"""Shared figure output: figures/<script stem>.pdf, stamped with the script and git commit."""

import subprocess
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[1] / "figures"


def variant_tick(name):
    """Short multi-line tick label of an engine_dpcr.py variant or adjoint case name,
    e.g. "DPCR + 8 rows, triangular" -> "DPCR\\n+8\\ntri."."""
    for old, new in (("DPCR + 8 rows", "DPCR\n+8"), ("explicit", "expl."), ("triangular", "tri."),
                     ("reused factor", "reused"), ("Jacobi PCR", "Jacobi\nPCR"), ("exact adjoint", "exact\nadjoint"),
                     (", ", "\n")):
        name = name.replace(old, new)
    return name


def save_fig(fig, script):
    """Save `fig` as figures/<stem of script>.pdf with the script path and git state in the PDF Subject."""
    script = Path(script).resolve()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=script.parent, text=True).strip())
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    # The experiments live in test_scripts/ and src/, not in the figure script, so all of it counts.
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", str(script.parent), "test_scripts", "src"],
                                    cwd=root, text=True).strip()
    out = FIGURES / f"{script.stem}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"Subject": f"{script.relative_to(root)} @ {rev}{'+dirty' if dirty else ''}"})
    return out
