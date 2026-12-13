"""训练窗口与结构化文件日志的双通道分流工具。"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.text import Text


CONSOLE_INFO_PREFIXES = (
    "[EpochStart]",
    "Epoch ",
    "train:",
    "val  :",
    "best :",
    "lr   :",
    "freeze:",
    "[EvalSummary]",
)


def _parse_kv_tokens(text: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for token in text.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        pairs[key] = value
    return pairs


def _compact_kv_text(text: str) -> str:
    parts: list[str] = []
    for token in text.split():
        if "=" in token:
            key, value = token.split("=", 1)
            parts.append(f"{key} {value}")
        else:
            parts.append(token)
    return "   ".join(parts)


def _sanitize_warning_text(message: str) -> str:
    text = message.strip()
    if text.startswith("WARN: "):
        text = text[6:]

    metric_drop = re.match(r"metric_drop \(best=([^,]+), current=([^)]+)\)", text)
    if metric_drop:
        best_value, current_value = metric_drop.groups()
        return f"metric_drop(best {best_value} -> current {current_value})"

    loss_spike = re.match(r"loss spike at step (\d+) \(loss=([^ ]+) avg20=([^)]+)\)", text)
    if loss_spike:
        step, loss_value, avg20 = loss_spike.groups()
        return f"loss spike at step {step} (loss {loss_value} avg20 {avg20})"

    text = text.replace("val_loss", "val loss")
    text = text.replace("train_loss", "train loss")
    text = text.replace("=", " ")
    return text


class _ConsoleRenderer:
    """把筛选后的 console 日志渲染成固定模板。"""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console(highlight=False)
        self._pending_epoch_summary: dict[str, Any] | None = None

    def emit(self, record: logging.LogRecord, message: str) -> None:
        if record.levelno >= logging.WARNING:
            self._handle_warning(message)
            return

        if message.startswith("[EpochStart]"):
            self._flush_epoch_summary()
            return

        if message.startswith("[EvalSummary]"):
            self._flush_epoch_summary()
            self._render_eval_summary(message)
            return

        if message.startswith("Epoch ") and message.endswith(" summary"):
            self._flush_epoch_summary()
            self._pending_epoch_summary = {
                "title": message,
                "train": "",
                "val": "",
                "best": "",
                "summary_rendered": False,
                "warnings_started": False,
            }
            return

        if self._pending_epoch_summary is not None:
            if message.startswith("train:"):
                self._pending_epoch_summary["train"] = _compact_kv_text(
                    message[len("train:") :].strip()
                )
                return
            if message.startswith("val  :"):
                self._pending_epoch_summary["val"] = _compact_kv_text(
                    message[len("val  :") :].strip()
                )
                return
            if message.startswith("best :"):
                self._pending_epoch_summary["best"] = _compact_kv_text(
                    message[len("best :") :].strip()
                )
                return
            if message.startswith("lr   :"):
                return
            if message.startswith("freeze:"):
                self._render_epoch_summary_if_needed()
                return

        self._console.print(message)

    def flush(self) -> None:
        self._flush_epoch_summary()

    def _handle_warning(self, message: str) -> None:
        if self._pending_epoch_summary is None:
            self._render_standalone_warning(message)
            return

        self._render_epoch_summary_if_needed()
        if not self._pending_epoch_summary.get("warnings_started", False):
            self._console.print("")
            self._console.print(Text("Warnings", style="bold yellow"))
            self._pending_epoch_summary["warnings_started"] = True
        self._console.print(_sanitize_warning_text(message))

    def _render_epoch_summary_if_needed(self) -> None:
        if self._pending_epoch_summary is None:
            return
        if self._pending_epoch_summary.get("summary_rendered", False):
            return

        self._console.print("")
        self._console.print(Text("Summary", style="bold white"))
        train_line = self._pending_epoch_summary.get("train", "")
        val_line = self._pending_epoch_summary.get("val", "")
        best_line = self._pending_epoch_summary.get("best", "")
        if train_line:
            self._console.print(f"train  {train_line}")
        if val_line:
            self._console.print(f"val    {val_line}")
        if best_line:
            self._console.print(f"best   {best_line}")
        self._pending_epoch_summary["summary_rendered"] = True

    def _flush_epoch_summary(self) -> None:
        if self._pending_epoch_summary is None:
            return
        self._render_epoch_summary_if_needed()
        self._pending_epoch_summary = None

    def _render_eval_summary(self, message: str) -> None:
        body = message[len("[EvalSummary]") :].strip()
        values = _parse_kv_tokens(body)
        split_name = values.pop("split", "n/a")
        ckpt_name = values.pop("ckpt", "n/a")
        loss_value = values.pop("loss", "n/a")
        metrics_text = _compact_kv_text(" ".join(f"{k}={v}" for k, v in values.items()))

        self._console.print("")
        self._console.print(Text("Evaluation", style="bold magenta"))
        self._console.print(f"split  {split_name}   ckpt {ckpt_name}")
        if metrics_text:
            self._console.print(f"loss   {loss_value}   {metrics_text}")
        else:
            self._console.print(f"loss   {loss_value}")

    def _render_standalone_warning(self, message: str) -> None:
        text = Text()
        text.append("Warning", style="bold yellow")
        text.append("  ")
        text.append(_sanitize_warning_text(message), style="yellow")
        self._console.print(text)


class _ConsoleMonitorFilter(logging.Filter):
    """只放行终端需要的简洁监控消息。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        message = record.getMessage()
        return any(message.startswith(prefix) for prefix in CONSOLE_INFO_PREFIXES)


class _ConsolePrintHandler(logging.Handler):
    """将筛选后的简洁消息安全写到终端。"""

    def __init__(self, console: Any | None = None) -> None:
        super().__init__()
        rich_console = console if isinstance(console, Console) else None
        self._renderer = _ConsoleRenderer(rich_console)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
            self._renderer.emit(record, message)
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        self._renderer.flush()
        super().flush()

    def close(self) -> None:
        self._renderer.flush()
        super().close()


def setup_logger(
    log_path: Path,
    name: str = "ricerolenet",
    *,
    console: Any | None = None,
) -> logging.Logger:
    """构建 console/file 双 handler logger。"""

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    logger.propagate = False

    log_path.parent.mkdir(parents=True, exist_ok=True)

    console_formatter = logging.Formatter("%(message)s")
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    console_handler = _ConsolePrintHandler(console=console)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(_ConsoleMonitorFilter())

    file_handler = logging.FileHandler(log_path, encoding="utf-8", mode="a")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(file_formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
