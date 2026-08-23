"""Wraps a tab's own content with its own dedicated, lazily-started Claude Assistant docked at the
bottom -- the per-tab-agent pattern used by Training/Simulation/Robot (see app.py), replacing the
single app-wide docked assistant. Lazy-start means opening a tab that has never been visited doesn't
spin up a CLI subprocess/API session nobody asked for; `ensure_agent_started()` is called by
MainWindow's nav-change handler the first time a page becomes current.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QSplitter, QVBoxLayout, QWidget

from claude_panel import ClaudeAssistantTab


class AgentDockedPage(QWidget):
    def __init__(self, body: QWidget, role_addendum: str, agent_label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.body = body
        self.agent_label = agent_label

        self.agent_tab = ClaudeAssistantTab(role_addendum=role_addendum, autostart=False)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(body)
        splitter.addWidget(self.agent_tab)
        splitter.setSizes([560, 240])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

    def ensure_agent_started(self) -> None:
        self.agent_tab.ensure_started()

    def stop_agent(self) -> None:
        self.agent_tab.stop()
