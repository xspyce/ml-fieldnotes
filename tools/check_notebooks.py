"""Validate and run each notebook in its own IPython kernel process."""

from pathlib import Path
import subprocess
import sys

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager


def execute(path: Path) -> None:
    """Run one notebook from a blank namespace, without opening a network port."""
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    manager = InProcessKernelManager()
    manager.start_kernel()
    try:
        shell = manager.kernel.shell
        shell.run_line_magic("matplotlib", "inline")
        for index, cell in enumerate(notebook.cells, start=1):
            if cell.cell_type == "code":
                result = shell.run_cell(cell.source, store_history=True)
                try:
                    result.raise_error()
                except Exception as exc:
                    raise RuntimeError(f"{path.name}, cell {index} failed") from exc
    finally:
        manager.shutdown_kernel()


def main() -> None:
    """Launch a fresh interpreter per study, using the current package installation."""
    if len(sys.argv) == 2:
        execute(Path(sys.argv[1]))
        return
    script = Path(__file__).resolve()
    examples = script.parents[1] / "examples"
    notebooks = sorted(examples.glob("*.ipynb"))
    if not notebooks:
        raise FileNotFoundError("no teaching notebooks found")
    for path in notebooks:
        print(f"Executing {path.name}", flush=True)
        subprocess.run([sys.executable, str(script), str(path)], cwd=examples, check=True)


if __name__ == "__main__":
    main()
