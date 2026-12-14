"""Small helpers shared by the numbered scripts."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path


class Logger:
    """print() that also appends to a log file."""

    def __init__(self, path: Path | None = None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        print(msg, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def df_to_markdown(df, index: bool = True, floatfmt: str = "{:.3g}") -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    esc = lambda v: str(v).replace("|", "\\|")  # client ids contain '|'
    cols = [esc(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, float) else esc(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def repo_on_path() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
