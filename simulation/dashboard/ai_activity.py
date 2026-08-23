"""AI Activity: a compact, timestamped log of what every per-tab Claude agent (Training/Simulation/
Robot, see agent_dock.py) has actually done (tool calls + their results), separate from each tab's
own conversational transcript. This is the "operator log" idea -- surfacing automation as
engineering-log entries ("19:42 [Training] Bash: git status / -> ...") rather than requiring you to
scroll back through several tabs' chats to see what changed and why. Each entry is labeled with
which agent produced it, since several may be active concurrently.

Deliberately just a listener on ClaudeSessionWorker's existing signals (see claude_session.py) --
no new automation logic here. It reads the same events each chat panel already renders.
"""

from __future__ import annotations

import html
from datetime import datetime

from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import QLabel, QTextBrowser, QVBoxLayout, QWidget

from theme import ACCENT, BAD, MUTED


class AIActivityPanel(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        heading = QLabel("AI Activity")
        heading.setObjectName("detailLabel")
        layout.addWidget(heading)
        self.subtitle = QLabel("Every tool call any agent (Training/Simulation/Robot) makes, and its result.")
        self.subtitle.setObjectName("mutedLabel")
        layout.addWidget(self.subtitle)

        self.log_view = QTextBrowser()
        layout.addWidget(self.log_view, stretch=1)

    def log_tool(self, agent_label: str, name: str, summary: str) -> None:
        self._append(f'<b style="color:{ACCENT};">{self._ts()} [{html.escape(agent_label)}] ⏺ {html.escape(name)}</b>'
                      f'(<code>{html.escape(summary)}</code>)')

    def log_result(self, agent_label: str, preview: str, is_error: bool) -> None:
        if not preview:
            return
        color = BAD if is_error else MUTED
        preview_html = html.escape(preview).replace("\n", "<br>&nbsp;&nbsp;&nbsp;&nbsp;")
        self._append(f'<span style="color:{color};">&nbsp;&nbsp;⎿ [{html.escape(agent_label)}] <code>{preview_html}</code></span>')

    def log_event(self, text: str) -> None:
        self._append(f'<i style="color:{MUTED};">{self._ts()} {html.escape(text)}</i>')

    def _ts(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _append(self, fragment: str) -> None:
        cursor = self.log_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not cursor.atBlockStart():
            cursor.insertBlock()
        cursor.insertHtml(fragment)
        self.log_view.setTextCursor(cursor)
        self.log_view.ensureCursorVisible()
