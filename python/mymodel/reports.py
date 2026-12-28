"""Structured Reports system for MyModel (errors, warnings, build & training events)."""

import datetime
import json
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional
from .system_log import system_log


class ReportLogger:
    def __init__(self, report_dir: str = "reports", filename: str = "xdp_report.jsonl"):
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.report_dir / filename

    def record(
        self,
        level: str,
        stage: str,
        message: str,
        hint: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        echo: bool = True,
    ) -> Dict[str, Any]:
        lvl = level.upper()
        entry: Dict[str, Any] = {
            "ts": datetime.datetime.utcnow().isoformat() + "Z",
            "level": lvl,
            "stage": stage,
            "message": message,
        }
        if hint:
            entry["hint"] = hint
        if extra:
            entry["extra"] = extra

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        if echo:
            line = f"[XDP-REPORT][{lvl}][{stage}] {message}"
            if hint:
                line += f" | Hint: {hint}"
            system_log(line, lvl)
        return entry

    def info(self, stage: str, message: str, **kwargs) -> Dict[str, Any]:
        return self.record("INFO", stage, message, **kwargs)

    def warn(self, stage: str, message: str, hint: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        return self.record("WARN", stage, message, hint=hint, **kwargs)

    def error(self, stage: str, message: str, hint: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        return self.record("ERROR", stage, message, hint=hint, **kwargs)

    def capture_exception(
        self, stage: str, exc: BaseException, hint: Optional[str] = None
    ) -> Dict[str, Any]:
        return self.error(
            stage,
            f"{type(exc).__name__}: {exc}",
            hint=hint,
            extra={"traceback": traceback.format_exc()},
        )

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return entries

    def generate_summary(self, out_path: Optional[str] = None) -> str:
        entries = self.read_all()
        counts = {"INFO": 0, "WARN": 0, "ERROR": 0}
        issues: List[Dict[str, Any]] = []

        for e in entries:
            lvl = e.get("level", "INFO")
            counts[lvl] = counts.get(lvl, 0) + 1
            if lvl in ("WARN", "ERROR"):
                issues.append(e)

        lines = [
            "# XDP-SYSTEM Report Summary",
            "",
            f"- **Total events:** {len(entries)}",
            f"- **INFO:** {counts.get('INFO', 0)}",
            f"- **WARN:** {counts.get('WARN', 0)}",
            f"- **ERROR:** {counts.get('ERROR', 0)}",
            f"- **Source log:** `{self.log_path}`",
            "",
            "## Warnings & Errors",
            "",
        ]
        if not issues:
            lines.append("No warnings or errors recorded.")
        else:
            for e in issues[-50:]:
                hint_part = f" — *Hint: {e['hint']}*" if e.get("hint") else ""
                lines.append(
                    f"- `[{e.get('ts', '')}]` **[{e.get('level')}]** `{e.get('stage')}`: {e.get('message')}{hint_part}"
                )

        md = "\n".join(lines) + "\n"
        target = Path(out_path) if out_path else (self.report_dir / "summary.md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(md, encoding="utf-8")
        return str(target)


_DEFAULT_LOGGER = ReportLogger()

info = _DEFAULT_LOGGER.info
warn = _DEFAULT_LOGGER.warn
error = _DEFAULT_LOGGER.error
record = _DEFAULT_LOGGER.record
capture_exception = _DEFAULT_LOGGER.capture_exception
read_all = _DEFAULT_LOGGER.read_all
generate_summary = _DEFAULT_LOGGER.generate_summary
