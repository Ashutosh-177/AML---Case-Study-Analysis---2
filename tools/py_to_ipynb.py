"""Convert a percent-format script (# %% / # %% [markdown] cells) into a Jupyter notebook.

Usage: python tools/py_to_ipynb.py predictive_maintenance.py predictive_maintenance.ipynb
"""
import sys

import nbformat


def convert(src: str, dst: str) -> None:
    lines = open(src, encoding="utf-8").read().splitlines()
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text.strip():
            cells.append(nbformat.v4.new_code_cell(text))

    for line in lines:
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.write(nb, dst)
    print(f"wrote {dst}: {len(cells)} cells")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
