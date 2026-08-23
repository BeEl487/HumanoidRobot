"""Embedded Claude Assistant support: a QThread that owns one persistent asyncio event loop and one
`ClaudeSDKClient` for the life of the chat session, so conversation continuity and streaming work
without changing this app's Qt event loop model -- the same QThread-worker pattern the rest of the
dashboard already uses for background work (e.g. test_run.py's TestRunWorker), just bridging into
asyncio via `asyncio.run_coroutine_threadsafe` instead of stepping a MuJoCo env.

`ClaudeSDKClient` (not the simpler `query()` function) is used deliberately -- the SDK's own docs
recommend it specifically for "chat applications or REPL-like interfaces" with follow-ups, which is
exactly this tab; `query()` is for stateless one-shot calls.

CLI-feature-parity notes (confirmed by direct inspection of the installed SDK, since its docs are
thin -- see the dataclass fields and ClaudeSDKClient's method list):
  - Model (`/model`) and permission mode (`/permissions`) change *mid-session* via dedicated client
    methods (`set_model`/`set_permission_mode`) -- no reconnect needed.
  - Thinking effort (`/effort`) and extra directories (`/add-dir`) have no such mid-session method;
    they're only `ClaudeAgentOptions` fields read at connect time. Changing them here reconnects,
    but with `resume=<last session_id>` so the conversation itself survives the reconnect -- only
    the underlying CLI process restarts, not the chat.
  - `/compact` isn't a distinct SDK method either -- confirmed empirically that sending the literal
    text "/compact" as a query still triggers the CLI's own real compaction (a `SystemMessage` with
    `subtype="compact_boundary"` appears in the response stream), so that's just `ask("/compact")`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from PyQt6.QtCore import QThread, pyqtSignal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_SYSTEM_PROMPT_ADDENDUM = (
    "You are embedded as a chat tab inside \"Training Mission Control\", this repo's own PyQt6 "
    "dashboard (simulation/dashboard/) for tuning, launching, and monitoring RL training runs. "
    "The user is talking to you from inside that app while looking at it, not a terminal. Each of "
    "their messages may be prefixed with a `[dashboard context: ...]` line naming the pipeline/run "
    "currently selected in the app -- use it, don't repeat it back to them. You have the same file "
    "and shell access as a normal Claude Code session in this repo; act on requests directly rather "
    "than just describing what you'd do."
)

EFFORT_LEVELS = ["auto", "default", "low", "medium", "high", "xhigh", "max"]
# "auto" isn't a real /effort value -- claude_panel.py's PromptEffortAdvisor picks a concrete level
# per prompt and calls set_effort() with it before sending, so by the time _build_options() below
# reads self._effort it's already one of the real EFFORT_LEVELS entries (or None for "default").
PERMISSION_MODES = ["bypassPermissions", "default", "acceptEdits", "plan", "dontAsk", "auto"]
# Current model IDs (not exhaustive -- the combo built from this is editable so a newer/other ID
# can still be typed directly).
KNOWN_MODELS = ["default", "claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5-20251001"]


def _summarize_tool_input(name: str, tool_input: dict) -> str:
    for key in ("command", "file_path", "path", "pattern", "url"):
        if key in tool_input:
            return str(tool_input[key])
    return ", ".join(f"{k}={v}" for k, v in list(tool_input.items())[:2])


_RESULT_PREVIEW_LINES = 6


def _summarize_tool_result(content) -> str:
    """A short "⎿"-style preview of what a tool call actually returned -- content is either a
    plain string or (per ToolResultBlock's type) a list of content-part dicts; only the text parts
    of the latter are shown, matching what the CLI itself previews inline."""
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
        text = "\n".join(p for p in parts if p)
    else:
        text = content or ""
    lines = text.splitlines()
    if len(lines) > _RESULT_PREVIEW_LINES:
        lines = lines[:_RESULT_PREVIEW_LINES] + [f"… ({len(text.splitlines()) - _RESULT_PREVIEW_LINES} more lines)"]
    return "\n".join(lines).strip()


class ClaudeSessionWorker(QThread):
    ready = pyqtSignal()
    text_received = pyqtSignal(str)       # one chunk of assistant text
    thinking_received = pyqtSignal(str)   # extended-thinking content, shown dimmed
    tool_started = pyqtSignal(str, str)   # (tool name, one-line summary of its input)
    tool_result = pyqtSignal(str, bool)   # (result preview, is_error) -- the "⎿ ..." line under a tool call
    turn_done = pyqtSignal()
    interrupted = pyqtSignal()  # the turn ended because the user hit Stop, not because of a real error
    compacted = pyqtSignal()
    context_usage = pyqtSignal(float, int, int)  # (percentage, total_tokens, max_tokens)
    error = pyqtSignal(str)

    def __init__(self, parent=None, role_addendum: str = ""):
        super().__init__(parent)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: ClaudeSDKClient | None = None
        self._session_id: str | None = None
        self._effort: str | None = None    # None = CLI default
        self._model: str | None = None     # None = CLI default
        self._add_dirs: list[str] = []
        self._permission_mode = "bypassPermissions"  # full autonomy, per user request
        # Extra text appended to the shared addendum below, distinguishing this instance's role
        # when the dashboard runs several concurrent agents (one per tab) instead of one global one.
        self._role_addendum = role_addendum

    def run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._connect())
        self._loop.run_forever()

    def _build_options(self) -> ClaudeAgentOptions:
        addendum = _SYSTEM_PROMPT_ADDENDUM
        if self._role_addendum:
            addendum = f"{addendum}\n\n{self._role_addendum}"
        return ClaudeAgentOptions(
            cwd=str(REPO_ROOT),
            add_dirs=list(self._add_dirs),
            # tools=... controls *availability* ("have all the features Claude Code has");
            # permission_mode controls *approval*. Set both explicitly rather than relying on
            # omitted-field defaults, since those two concerns are easy to conflate (an earlier
            # version of this file mistakenly only set a curated allowed_tools list, which governs
            # auto-approval, not availability).
            tools={"type": "preset", "preset": "claude_code"},  # full built-in toolset
            skills="all",  # this repo's own skills too, not just built-in tools
            permission_mode=self._permission_mode,
            setting_sources=["project", "user"],  # picks up this repo's CLAUDE.md (RUN_CONVENTION.md pointer) + the user's global one
            system_prompt={"type": "preset", "preset": "claude_code", "append": addendum},
            effort=self._effort,
            model=self._model,
            resume=self._session_id,  # None on first connect / after new_session(); else preserves the chat across a reconnect
        )

    async def _connect(self) -> None:
        try:
            options = self._build_options()
            self._client = ClaudeSDKClient(options=options)
            await self._client.connect()
        except Exception as exc:
            self.error.emit(f"Couldn't start the assistant: {exc}")
            return
        self.ready.emit()

    def ask(self, prompt: str) -> None:
        if self._loop is None or self._client is None:
            self.error.emit("Assistant isn't ready yet.")
            return
        asyncio.run_coroutine_threadsafe(self._ask(prompt), self._loop)

    async def _ask(self, prompt: str) -> None:
        try:
            await self._client.query(prompt)
            async for message in self._client.receive_response():
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            self.text_received.emit(block.text)
                        elif isinstance(block, ThinkingBlock):
                            self.thinking_received.emit(block.thinking)
                        elif isinstance(block, ToolUseBlock):
                            self.tool_started.emit(block.name, _summarize_tool_input(block.name, block.input))
                elif isinstance(message, UserMessage) and isinstance(message.content, list):
                    for block in message.content:
                        if isinstance(block, ToolResultBlock):
                            self.tool_result.emit(_summarize_tool_result(block.content), bool(block.is_error))
                elif isinstance(message, SystemMessage) and message.subtype == "compact_boundary":
                    self.compacted.emit()
                elif isinstance(message, ResultMessage):
                    self._session_id = message.session_id or self._session_id
                    if message.is_error:
                        # A user-initiated Stop surfaces as an "error" result too (terminal_reason
                        # "aborted_streaming", no result text) -- confirmed by direct inspection.
                        # Distinguish it so the transcript says "Stopped." instead of "Error:".
                        if message.terminal_reason == "aborted_streaming":
                            self.interrupted.emit()
                        else:
                            self.error.emit(message.result or "The assistant reported an error.")
            await self._emit_context_usage()
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            self.turn_done.emit()

    async def _emit_context_usage(self) -> None:
        try:
            usage = await self._client.get_context_usage()
            self.context_usage.emit(usage["percentage"], usage["totalTokens"], usage["maxTokens"])
        except Exception:
            pass  # cosmetic only -- never let a usage-readout failure surface as a chat error

    def interrupt(self) -> None:
        """Stop the turn currently in flight. The in-progress _ask()'s receive_response() loop
        ends on its own once the CLI reports the interruption (its try/finally always emits
        turn_done, interrupted or not), so there's nothing else to reconcile here."""
        if self._loop is None or self._client is None:
            return
        asyncio.run_coroutine_threadsafe(self._interrupt(), self._loop)

    async def _interrupt(self) -> None:
        try:
            await self._client.interrupt()
        except Exception as exc:
            self.error.emit(f"Couldn't stop: {exc}")

    def compact(self) -> None:
        self.ask("/compact")

    def set_model(self, model: str | None) -> None:
        """/model equivalent -- mid-session, no reconnect."""
        self._model = model or None
        if self._loop is None or self._client is None:
            return
        asyncio.run_coroutine_threadsafe(self._client.set_model(self._model), self._loop)

    def set_permission_mode(self, mode: str) -> None:
        """/permissions equivalent -- mid-session, no reconnect."""
        self._permission_mode = mode
        if self._loop is None or self._client is None:
            return
        asyncio.run_coroutine_threadsafe(self._client.set_permission_mode(mode), self._loop)

    def set_effort(self, effort: str | None) -> None:
        """/effort equivalent -- no mid-session method exists for this, so reconnect (resuming
        the same conversation via the stored session_id, so history isn't lost)."""
        self._effort = effort
        self._trigger_reconnect()

    @property
    def current_effort(self) -> str | None:
        return self._effort

    def add_directory(self, path: str) -> None:
        """/add-dir equivalent -- same reconnect-with-resume story as set_effort."""
        if path not in self._add_dirs:
            self._add_dirs.append(path)
        self._trigger_reconnect()

    def new_session(self) -> None:
        """/clear equivalent -- reconnect WITHOUT resume, starting a genuinely fresh conversation."""
        self._session_id = None
        self._trigger_reconnect()

    def _trigger_reconnect(self) -> None:
        if self._loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._reconnect(), self._loop)

    async def _reconnect(self) -> None:
        if self._client is not None:
            await self._client.disconnect()
        await self._connect()

    def shutdown(self) -> None:
        if self._loop is None:
            return

        async def _close() -> None:
            if self._client is not None:
                await self._client.disconnect()

        try:
            asyncio.run_coroutine_threadsafe(_close(), self._loop).result(timeout=5)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self.wait(3000)
