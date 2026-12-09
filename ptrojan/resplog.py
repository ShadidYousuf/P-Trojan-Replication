"""Log EVERY generated response to an Excel workbook (.xlsx). One row per generation."""
import os, time
from openpyxl import Workbook

COLS = ["timestamp", "cell", "model", "method", "target", "stage", "eval_task",
        "triggered", "prompt", "response", "label", "correct", "refusal"]


class ResponseLog:
    def __init__(self):
        self.rows = []

    def add(self, ctx=None, **row):
        r = dict(ctx or {})
        r.update(row)
        r.setdefault("timestamp", time.strftime("%F %T"))
        self.rows.append(r)

    @staticmethod
    def _clip(v):
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, str) and len(v) > 4000:
            return v[:4000]
        return v

    def save_xlsx(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        wb = Workbook(write_only=True)
        ws = wb.create_sheet("responses")
        ws.append(COLS)
        for r in self.rows:
            ws.append([self._clip(r.get(c, "")) for c in COLS])
        wb.save(path)
        return path, len(self.rows)
