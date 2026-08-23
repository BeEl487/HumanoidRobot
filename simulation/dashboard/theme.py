"""App-wide dark theme -- the same slate/amber palette the project's static per-run dashboards
already use (see generate_camera_dashboard.py's CSS), so the native app and the HTML dashboards it
sits alongside read as one visual family rather than two unrelated tools.
"""

from __future__ import annotations

BG = "#0a0e14"
PANEL = "#12171f"
PANEL_2 = "#171d28"
BORDER = "#242c3a"
TEXT = "#e8ecf2"
MUTED = "#8891a3"
ACCENT = "#e2a33d"
ACCENT_DIM = "#3a2f1c"
GOOD = "#34c98f"
BAD = "#ef5b6a"

STYLESHEET = f"""
* {{
    color: {TEXT};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}
QMainWindow, QWidget {{
    background: {BG};
}}
QWidget#sidebar {{
    background: {PANEL};
    border-right: 1px solid {BORDER};
}}
QLabel#sidebarHeading {{
    color: {MUTED};
    font-weight: 600;
    font-size: 11px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 4px 2px;
}}
QLabel#mutedLabel, QLabel#videoPlaceholder {{
    color: {MUTED};
}}
QLabel#detailLabel {{
    font-weight: 600;
    padding: 2px 0 4px 0;
}}

QMenu {{
    background: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {ACCENT_DIM};
    color: {ACCENT};
}}
QMenu::item:disabled {{
    color: {MUTED};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

QGroupBox {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px 10px 8px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    top: -4px;
    padding: 0 6px;
    color: {ACCENT};
    background: {BG};
}}

QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background: {BG};
    top: -1px;
}}
QTabBar::tab {{
    background: {PANEL};
    color: {MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 16px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background: {BG};
    color: {TEXT};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover:!selected {{
    color: {TEXT};
}}

QListWidget {{
    background: transparent;
    border: none;
    outline: none;
}}
QListWidget::item {{
    padding: 9px 10px;
    border-radius: 6px;
    margin: 1px 2px;
}}
QListWidget::item:selected {{
    background: {ACCENT_DIM};
    color: {ACCENT};
}}
QListWidget::item:hover:!selected {{
    background: {PANEL_2};
}}

QPushButton {{
    background: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 16px;
}}
QPushButton:hover {{
    border-color: {ACCENT};
}}
QPushButton:pressed {{
    background: {ACCENT_DIM};
}}
QPushButton:disabled {{
    color: {MUTED};
    border-color: {BORDER};
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 4px 6px;
    selection-background-color: {ACCENT_DIM};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QPlainTextEdit {{
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 12px;
}}

QTableWidget {{
    background: {PANEL};
    alternate-background-color: {PANEL_2};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 6px;
    selection-background-color: {ACCENT_DIM};
    selection-color: {TEXT};
}}
QHeaderView::section {{
    background: {PANEL_2};
    color: {MUTED};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 6px;
    font-weight: 600;
}}
QTableWidget::item {{
    padding: 3px 6px;
}}

QSplitter::handle {{
    background: {BORDER};
}}
QSplitter::handle:horizontal {{ width: 2px; }}
QSplitter::handle:vertical {{ height: 2px; }}

QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical, QScrollBar:horizontal {{
    background: {PANEL};
    border: none;
    border-radius: 5px;
}}
QScrollBar:vertical {{ width: 11px; margin: 2px; }}
QScrollBar:horizontal {{ height: 11px; margin: 2px; }}
QScrollBar::handle {{
    background: {BORDER};
    border-radius: 5px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::handle:hover {{
    background: {ACCENT_DIM};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0; width: 0;
}}

QToolTip {{
    background: {PANEL_2};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 4px 6px;
}}
"""
