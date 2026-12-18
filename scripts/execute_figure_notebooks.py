"""Execute notebook copies locally or check that tracked sources are clean."""
import argparse
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def clean(nb):
    nb["metadata"] = {k: v for k, v in nb["metadata"].items() if k == "kernelspec"}
    for cell in nb["cells"]:
        cell["metadata"] = {}
        cell.pop("attachments", None)
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    return nb


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        temporary = Path(f.name)
        f.write(content)
    try:
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Reject saved outputs and execution metadata")
    mode.add_argument("--clean", action="store_true", help="Strip local outputs from source notebooks")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--figure", type=int, choices=range(1, 7), action="append")
    select.add_argument("--model", action="store_true", help="Run only the self-contained model example")
    parser.add_argument("--figures-dir", type=Path, help="Local PNG directory for supplementary previews")
    args = parser.parse_args()
    if args.figures_dir:
        directory = args.figures_dir.expanduser().resolve()
        if not directory.is_dir():
            parser.error(f"Missing local figure directory {directory}")
        os.environ["SPIKE_FIGURE_DIR"] = str(directory)
    if args.model:
        paths = [NOTEBOOKS / "run_spike.ipynb"]
    elif args.figure:
        paths = [NOTEBOOKS / f"figure{n}.ipynb" for n in args.figure]
    else:
        paths = sorted(NOTEBOOKS.glob("*.ipynb"))

    for source in paths:
        raw = source.read_text(encoding="utf-8")
        notebook = clean(json.loads(raw))
        if args.check or args.clean:
            if notebook != json.loads(raw):
                if args.check:
                    raise SystemExit(f"Clear notebook outputs before committing {source.name}")
                write_atomic(source, json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
            continue
        import nbformat
        from nbclient import NotebookClient

        nb = nbformat.from_dict(notebook)
        nbformat.validate(nb)
        client = NotebookClient(nb, timeout=600, kernel_name="python3",
                                resources={"metadata": {"path": str(NOTEBOOKS)}})
        client.execute()
        if source.read_text(encoding="utf-8") != raw:
            raise RuntimeError(f"Notebook source changed during execution: {source}")
        target = ROOT / "outputs" / "executed_notebooks" / source.name
        write_atomic(target, nbformat.writes(nb))
        if args.model or source.name == "run_spike.ipynb":
            print(f"Executed model notebook in {target}")
        else:
            n = sum(
                bool({"image/png", "image/svg+xml"}.intersection(o.get("data", {})))
                for c in nb.cells for o in c.get("outputs", [])
            )
            print(f"{source.name}: {n} figure previews" if n else f"{source.name}: no local figures supplied")
    if args.check or args.clean:
        print(f"Checked {len(paths)} source notebooks")


if __name__ == "__main__":
    main()
