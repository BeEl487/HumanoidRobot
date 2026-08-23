"""Claude Assistant tab: a native chat panel wired to claude_session.ClaudeSessionWorker, with a
settings row exposing the same controls the terminal CLI's slash commands give you -- /model,
/effort, /permissions, /compact, /add-dir -- see claude_session.py's module docstring for which of
these are mid-session SDK calls versus a resume-preserving reconnect.

Assistant text is rendered as real Markdown (Qt's own GitHub-dialect Markdown support --
QTextCursor.insertMarkdown -- not hand-rolled bold/code substitution), tool calls use the CLI's own
"⏺ Tool(summary)" bullet convention, and user turns are shown as a quoted block, matching how the
terminal actually presents a session rather than a generic chat-bubble look.

Streaming a *complete* rendered Markdown block on every chunk (instead of appending each raw text
chunk in isolation) is deliberate: Markdown, unlike plain text, has meaning that spans chunk
boundaries (e.g. a fenced code block or a `**bold**` run split across two SDK messages) -- inserting
each fragment independently would parse each one out of context and could easily mis-render. Re-
rendering the whole accumulated response into the same document range each time sidesteps that at
the cost of a bit of redundant work, which is negligible at this text volume.
"""

from __future__ import annotations

import html

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from claude_session import EFFORT_LEVELS, KNOWN_MODELS, PERMISSION_MODES, ClaudeSessionWorker
from discovery import RunSummary
from pipelines import PipelineAdapter
from prompt_effort import infer_effort
from theme import ACCENT, BAD, MUTED


class PromptInput(QTextEdit):
    """A multi-line input box, matching the CLI's own prompt: Enter submits, Shift+Enter inserts a
    newline (a plain QLineEdit can't do that at all)."""

    submitted = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setPlaceholderText("Ask about your training runs, or tell it what to do… (Shift+Enter for a newline)")
        self.setAcceptRichText(False)
        self.setFixedHeight(64)
        self.setTabChangesFocus(True)

    def keyPressEvent(self, event) -> None:  # noqa: N802 -- Qt's naming convention
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class ClaudeAssistantTab(QWidget):
    def __init__(self, parent: QWidget | None = None, role_addendum: str = "", autostart: bool = True):
        super().__init__(parent)
        self._context_line = ""
        self._ready = False
        self._busy = False
        self._started = False
        self._queued_prompt: str | None = None

        layout = QVBoxLayout(self)

        header = QHBoxLayout()
        self.status_label = QLabel("Starting Claude…")
        self.status_label.setObjectName("mutedLabel")
        header.addWidget(self.status_label)
        header.addStretch()
        self.usage_label = QLabel("")
        self.usage_label.setObjectName("mutedLabel")
        header.addWidget(self.usage_label)
        self.new_session_button = QPushButton("New session")
        self.new_session_button.setToolTip("/clear -- start a genuinely fresh conversation")
        self.new_session_button.clicked.connect(self._new_session)
        header.addWidget(self.new_session_button)
        layout.addLayout(header)

        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Effort:"))
        self.effort_combo = QComboBox()
        self.effort_combo.addItems(EFFORT_LEVELS)
        self.effort_combo.setToolTip(
            "/effort -- thinking amount. \"auto\" picks a level per message from the prompt itself "
            "(prompt_effort.py) instead of a fixed level for the whole session. Changing the actual "
            "effort level restarts the CLI process but keeps the conversation -- with \"auto\" this "
            "can happen right before sending, whenever the inferred level differs from the last one."
        )
        self.effort_combo.currentTextChanged.connect(self._on_effort_changed)
        settings_row.addWidget(self.effort_combo)

        settings_row.addWidget(QLabel("Permissions:"))
        self.permission_combo = QComboBox()
        self.permission_combo.addItems(PERMISSION_MODES)
        self.permission_combo.setToolTip("/permissions -- bypassPermissions is full autonomy (no per-tool prompts).")
        self.permission_combo.currentTextChanged.connect(self._on_permission_changed)
        settings_row.addWidget(self.permission_combo)

        settings_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(KNOWN_MODELS)
        self.model_combo.setToolTip("/model -- \"default\" = CLI default.")
        self.model_combo.setMinimumWidth(200)
        self.model_combo.activated.connect(self._on_model_changed)
        settings_row.addWidget(self.model_combo)

        self.add_dir_button = QPushButton("+ Add folder…")
        self.add_dir_button.setToolTip("/add-dir -- give the assistant access outside this repo.")
        self.add_dir_button.clicked.connect(self._on_add_dir)
        settings_row.addWidget(self.add_dir_button)

        self.compact_button = QPushButton("Compact")
        self.compact_button.setToolTip("/compact -- summarize the conversation so far to free up context.")
        self.compact_button.clicked.connect(self._on_compact)
        settings_row.addWidget(self.compact_button)

        settings_row.addStretch()
        layout.addLayout(settings_row)
        self._settings_widgets = [
            self.effort_combo, self.permission_combo, self.model_combo,
            self.add_dir_button, self.compact_button,
        ]

        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        layout.addWidget(self.transcript, stretch=1)

        input_row = QHBoxLayout()
        self.input_edit = PromptInput()
        self.input_edit.submitted.connect(self._send)
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self._on_send_button)
        input_row.addWidget(self.input_edit, stretch=1)
        input_row.addWidget(self.send_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(input_row)

        self._set_busy(True)  # stays disabled until the worker signals ready

        self.worker = ClaudeSessionWorker(self, role_addendum=role_addendum)
        self.worker.ready.connect(self._on_ready)
        self.worker.text_received.connect(self._on_text)
        self.worker.thinking_received.connect(self._on_thinking)
        self.worker.tool_started.connect(self._on_tool)
        self.worker.tool_result.connect(self._on_tool_result)
        self.worker.turn_done.connect(self._on_turn_done)
        self.worker.interrupted.connect(self._on_interrupted)
        self.worker.compacted.connect(self._on_compacted)
        self.worker.context_usage.connect(self._on_context_usage)
        self.worker.error.connect(self._on_error)
        if autostart:
            self.ensure_started()
        else:
            self.status_label.setText("Not started — open this tab to connect.")

        # Reflect the worker's own defaults (permission_combo/effort_combo start on their first
        # item -- bypassPermissions/default -- which already match ClaudeSessionWorker's defaults,
        # so no explicit sync call is needed here).

    def ensure_started(self) -> None:
        """Lazily connect the underlying CLI session on first use, so a tab that's never been
        opened doesn't hold an idle CLI subprocess/API session (see agent_dock.py)."""
        if self._started:
            return
        self._started = True
        self.worker.start()

    def submit_prompt(self, text: str) -> None:
        """Programmatic equivalent of typing `text` and pressing Send -- used by mujoco_viewer.py's
        "Add sensor" pick flow to hand the agent a ready-made edit request without the user having
        to retype what they just clicked/named in the 3D view."""
        self.ensure_started()
        self._append_user_line(text)
        prompt = f"{self._context_line}\n{text}" if self._context_line else text
        self._dispatch(prompt, source_text=text)

    def _dispatch(self, prompt: str, source_text: str) -> None:
        """Sends `prompt` now if the worker is ready/idle and (in "auto" effort mode) already on
        the right effort level for `source_text`; otherwise queues it. Queuing happens for two
        different reasons that both resolve the same way -- either the CLI session hasn't connected
        yet (_on_ready fires later) or an effort-level reconnect was just triggered (also lands on
        _on_ready) -- so both flush through the same _queued_prompt/_flush_queued_prompt path."""
        if self.effort_combo.currentText() == "auto":
            wanted = infer_effort(source_text)
            if self.worker.current_effort != wanted:
                self._append_html(
                    f'<i style="color:{MUTED};">— auto effort: {html.escape(wanted)}, reconnecting —</i>',
                    top_margin=4,
                )
                self._queued_prompt = prompt
                self._set_busy(True)
                self.worker.set_effort(wanted)
                return
        if self._ready and not self._busy:
            self._set_busy(True)
            self.worker.ask(prompt)
        else:
            self._queued_prompt = prompt

    def _flush_queued_prompt(self) -> None:
        if self._queued_prompt is not None and self._ready and not self._busy:
            prompt, self._queued_prompt = self._queued_prompt, None
            self._set_busy(True)
            self.worker.ask(prompt)

    def set_context(self, pipeline: PipelineAdapter, run: RunSummary | None) -> None:
        # Includes the run's actual folder path (not just its name) so the agent can go read/write
        # files there directly (manifest.json, analysis_*.md, checkpoints/, videos/) without first
        # having to ask or guess where it lives -- this is "what am I looking at right now" context,
        # refreshed on every pipeline/run switch.
        run_part = f" · run: {run.name} (version) · run_dir: {run.run_dir}" if run is not None else " · no run selected"
        self._context_line = f"[dashboard context: pipeline={pipeline.id}{run_part}]"

    def stop(self) -> None:
        self.worker.shutdown()

    # -- worker signal handlers -------------------------------------------------

    def _on_ready(self) -> None:
        self._ready = True
        self._set_busy(False)
        self._flush_queued_prompt()

    def _on_text(self, text: str) -> None:
        # Each text_received call already carries one *complete* TextBlock (partial-message/
        # token-level streaming is deliberately off -- see claude_session.py), so it's always
        # syntactically self-contained Markdown, safe to render in one insertMarkdown() call.
        # The bullet is plain text baked into that same markdown source (not a separate colored
        # HTML span) so it sits inline before the response on the same line, like the CLI's own
        # "⏺ <response>" -- splitting it into two calls would put the bullet on its own line
        # instead (block separation is real, not just a CSS margin -- see _begin_block).
        self._append_markdown(f"⏺ {text}", top_margin=10)

    def _on_thinking(self, text: str) -> None:
        self._append_html(
            f'<span style="color:{MUTED}; font-style:italic;">{html.escape(text)}</span>',
            top_margin=10,
        )

    def _on_tool(self, name: str, summary: str) -> None:
        self._append_html(
            f'<span style="color:{ACCENT};">⏺</span> '
            f'<b>{html.escape(name)}</b>(<code>{html.escape(summary)}</code>)',
            top_margin=6,
        )

    def _on_tool_result(self, preview: str, is_error: bool) -> None:
        if not preview:
            return
        color = BAD if is_error else MUTED
        # Indented, monospace, dimmed -- the CLI's own "⎿ <output preview>" convention. Escaped
        # HTML (not Markdown): this is raw tool output, not something meant to be interpreted as
        # formatting -- a stray "*" or "_" in a file listing or diff shouldn't turn into emphasis.
        preview_html = html.escape(preview).replace("\n", "<br>&nbsp;&nbsp;")
        self._append_html(
            f'<span style="color:{color};">&nbsp;&nbsp;⎿ <code>{preview_html}</code></span>',
            top_margin=1,
        )

    def _on_turn_done(self) -> None:
        self._set_busy(False)
        self._flush_queued_prompt()

    def _on_interrupted(self) -> None:
        self._append_html(f'<i style="color:{MUTED};">⎿ Stopped.</i>', top_margin=4)

    def _on_compacted(self) -> None:
        self._append_html(f'<i style="color:{MUTED};">⎿ Context compacted.</i>', top_margin=4)

    def _on_context_usage(self, percentage: float, total_tokens: int, max_tokens: int) -> None:
        self.usage_label.setText(f"Context: {percentage:.0f}% ({total_tokens:,}/{max_tokens:,})")

    def _on_error(self, message: str) -> None:
        self._append_html(f'<b style="color:{BAD};">⎿ Error:</b> {html.escape(message)}', top_margin=4)
        self._set_busy(False)

    # -- UI actions ---------------------------------------------------------

    def _on_send_button(self) -> None:
        # One button, two jobs: while a turn is in flight it reads "Stop" and interrupts it;
        # otherwise it reads "Send". Keeping it a single control (rather than a separate disabled
        # Stop button) matches how the input row already behaves -- one thing to look at.
        if self._busy:
            self.worker.interrupt()
        else:
            self._send()

    def _send(self) -> None:
        text = self.input_edit.toPlainText().strip()
        if not text:
            return
        self.input_edit.clear()
        self._append_user_line(text)
        prompt = f"{self._context_line}\n{text}" if self._context_line else text
        self._dispatch(prompt, source_text=text)

    def _on_compact(self) -> None:
        if self._busy:
            return
        self._append_user_line("/compact")
        self._set_busy(True)
        self.worker.compact()

    def _on_effort_changed(self, text: str) -> None:
        if not self._ready:
            return  # combo populates during __init__, before the worker connects for the first time
        if text == "auto":
            # Nothing to reconnect for yet -- "auto" itself isn't a real /effort value, just a mode;
            # the actual level (and the reconnect it needs) is picked per-message in _dispatch().
            self._append_html(f'<i style="color:{MUTED};">— effort mode: auto (picked per message) —</i>', top_margin=4)
            return
        effort = None if text == "default" else text
        self._append_html(f'<i style="color:{MUTED};">— effort set to {html.escape(text)}, reconnecting —</i>', top_margin=4)
        self._set_busy(True)
        self.worker.set_effort(effort)

    def _on_permission_changed(self, text: str) -> None:
        if not self._ready:
            return
        self._append_html(f'<i style="color:{MUTED};">— permission mode set to {html.escape(text)} —</i>', top_margin=4)
        self.worker.set_permission_mode(text)  # mid-session -- no busy/reconnect needed

    def _on_model_changed(self) -> None:
        model = self.model_combo.currentText().strip()
        if model == "default":
            model = ""
        self._append_html(f'<i style="color:{MUTED};">— model set to {html.escape(model or "default")} —</i>', top_margin=4)
        self.worker.set_model(model or None)  # mid-session -- no busy/reconnect needed

    def _on_add_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Add folder for Claude to access")
        if not path:
            return
        self._append_html(f'<i style="color:{MUTED};">— folder added: {html.escape(path)}, reconnecting —</i>', top_margin=4)
        self._set_busy(True)
        self.worker.add_directory(path)

    def _new_session(self) -> None:
        self.transcript.clear()
        self.usage_label.setText("")
        self._set_busy(True)
        self.worker.new_session()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.input_edit.setEnabled(self._ready and not busy)
        self.new_session_button.setEnabled(self._ready and not busy)
        for widget in self._settings_widgets:
            widget.setEnabled(self._ready and not busy)
        self.send_button.setEnabled(self._ready)
        self.send_button.setText("Stop" if busy else "Send")
        if not self._ready:
            self.status_label.setText("Starting Claude…")
        elif busy:
            self.status_label.setText("Thinking…")
        else:
            self.status_label.setText("Ready.")

    # -- transcript rendering -------------------------------------------------

    def _begin_block(self, top_margin: int) -> QTextCursor:
        # Consecutive insertHtml()/insertMarkdown() calls do NOT reliably start new paragraphs on
        # their own -- a single-<p>-per-call fragment inserted mid-document can get absorbed into
        # whatever block the cursor is already in rather than becoming its own block (confirmed:
        # without this, a user line + a tool-call line + the assistant's reply all landed in one
        # merged paragraph). insertBlock() is the actual Qt API for "start a new paragraph here",
        # so every _append_* call goes through this instead of trusting HTML block tags to do it.
        cursor = self.transcript.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not cursor.atBlockStart():
            cursor.insertBlock()
        block_format = cursor.blockFormat()
        block_format.setTopMargin(top_margin)
        cursor.setBlockFormat(block_format)
        return cursor

    def _append_html(self, fragment: str, top_margin: int = 6) -> None:
        cursor = self._begin_block(top_margin)
        cursor.insertHtml(fragment)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()

    def _append_user_line(self, text: str) -> None:
        # The CLI's own "> " prompt convention for what you typed, rather than a "You:" chat label.
        self._append_html(f'<span style="color:{MUTED};">&gt; {html.escape(text)}</span>', top_margin=12)

    def _append_markdown(self, text: str, top_margin: int = 6) -> None:
        cursor = self._begin_block(top_margin)
        cursor.insertMarkdown(text)  # defaults to QTextDocument.MarkdownDialectGitHub
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()
