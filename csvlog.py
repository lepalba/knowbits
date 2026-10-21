"""
Minimal append-only CSV logging. No wandb by default: a run is a directory with
log.csv / val.csv / grow_events.csv / config.json, which is what gets shipped back
from the GPU box for analysis.
"""

import csv
import os

class CsvLogger:
    """ Appends rows to a CSV, writing the header only when the file is new (so that
    resuming a run from a checkpoint keeps appending to the same file). """

    def __init__(self, path, fields):
        self.path = path
        self.fields = list(fields)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        is_new = not os.path.exists(path) or os.path.getsize(path) == 0
        if not is_new:
            # resuming into an existing file: refuse to append rows the header does not
            # describe, which would silently produce a CSV nothing can read back
            with open(path, newline='') as existing:
                header = next(csv.reader(existing), [])
            if header != self.fields:
                raise ValueError(
                    f"{path} was written with a different set of columns.\n"
                    f"  on disk: {header}\n  expected: {self.fields}\n"
                    f"Move the old run directory aside, or resume with the code that wrote it.")
        self.f = open(path, 'a', newline='')
        self.writer = csv.DictWriter(self.f, fieldnames=self.fields)
        if is_new:
            self.writer.writeheader()
            self.f.flush()

    def log(self, **row):
        assert set(row) == set(self.fields), \
            f"{self.path}: expected {self.fields}, got {sorted(row)}"
        self.writer.writerow(row)
        self.f.flush()  # runs are long and get interrupted; never buffer results

    def close(self):
        self.f.close()
