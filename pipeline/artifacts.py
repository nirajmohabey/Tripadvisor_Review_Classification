"""File size and spreadsheet guards for model run artifacts."""

import io
from pathlib import Path
import unicodedata

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_RUN_BYTES = 64 * 1024 * 1024


class LimitedFile(io.BufferedWriter):
    def __init__(self, path, budget):
        super().__init__(io.FileIO(path, "x"))
        self.budget = min(MAX_FILE_BYTES, budget)

    def write(self, data):
        if self.tell() + memoryview(data).nbytes > self.budget:
            raise ValueError("Artifact exceeds the file or run budget")
        return super().write(data)


def binary_output(path: Path):
    # Writes in a staging directory are serial. Reserve the remaining budget
    # before opening each artifact so a failed run also stays inside the limit.
    folder = path.parent.parent if path.parent.name == "models" else path.parent
    used = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.name == "run" else 0
    return LimitedFile(path, MAX_RUN_BYTES - used)


def text_output(path: Path):
    return io.TextIOWrapper(binary_output(path), encoding="utf-8", newline="")


def spreadsheet_cell(value):
    if isinstance(value, str):
        for char in value:
            if char.isspace() or unicodedata.category(char) in {"Cc", "Cf"}:
                continue
            if char in "=+-@":
                return "'" + value
            break
    return value


def write_predictions(frame, path: Path):
    export = frame.copy()
    for column in frame.columns:
        export[column] = frame[column].map(spreadsheet_cell)
    export.columns = [spreadsheet_cell(name) for name in frame.columns]
    with text_output(path) as stream:
        export.to_csv(stream, index=False)
