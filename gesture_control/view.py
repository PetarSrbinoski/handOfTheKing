"""Tkinter live debug view (Windows runtime; tkinter imported lazily).

Shows camera availability, state, Controlling Hand, tracking, pose, arming
progress, and recent desktop actions / suppression reasons. Pause blanks the
preview. Closing the window shuts the session down.
"""

from __future__ import annotations

from typing import Any, Callable

from .model import StatusReport


class DebugView:
    def __init__(
        self,
        on_pause: Callable[[], object],
        on_resume: Callable[[], object],
        on_close_view: Callable[[], object],
        on_quit: Callable[[], object],
    ) -> None:
        import tkinter as tk  # noqa: PLC0415 — lazy runtime dependency
        from tkinter import ttk  # noqa: PLC0415

        self._tk = tk
        self._ttk = ttk
        self._on_pause = on_pause
        self._on_resume = on_resume
        self._on_close_view = on_close_view
        self._on_quit = on_quit
        root = self._root = tk.Tk()
        root.title("gesture-control debug")
        root.protocol("WM_DELETE_WINDOW", self.hide)
        self._canvas = tk.Canvas(root, width=640, height=480, bg="black")
        self._canvas.grid(row=0, column=0, rowspan=6)
        self._labels: dict[str, ttk.Label] = {}
        for i, key in enumerate(
            ("state", "camera", "tracking", "hand", "pose", "gesture", "mode", "action", "key", "scroll", "suppressed")
        ):
            lbl = ttk.Label(root, text=f"{key}: -")
            lbl.grid(row=i, column=1, sticky="w")
            self._labels[key] = lbl
        self._bar = ttk.Progressbar(root, length=200, maximum=100)
        self._bar.grid(row=7, column=1, sticky="w")
        self._events = tk.Listbox(root, height=8, width=50)
        self._events.grid(row=8, column=0, columnspan=2, sticky="w")
        self._show_btn = ttk.Button(root, text="Show preview", command=self.show)
        self._show_btn.grid(row=9, column=1, sticky="w")
        root.bind("p", lambda e: self._on_pause())
        root.bind("r", lambda e: self._on_resume())
        root.bind("q", lambda e: self._on_quit())
        self._blurred = False
        self._hidden = False
        self._photo: Any = None

    @property
    def root(self) -> Any:
        return self._root

    def hide(self) -> None:
        # Closing the preview stops rendering only; status and keys stay live.
        self._hidden = True
        self._canvas.grid_remove()

    @property
    def hidden(self) -> bool:
        return self._hidden

    def show(self) -> None:
        # Restore the preview from the surviving status surface.
        self._hidden = False
        self._canvas.grid()

    def render(
        self,
        report: StatusReport,
        bgr: Any | None,
        hand_landmarks: list[tuple[float, float, float]] | None,
        camera_ok: bool,
    ) -> None:
        tk = self._tk
        if self._hidden:
            # Preview gone; status labels keep updating so controls stay visible.
            pass
        else:
            self._canvas.delete("all")  # no accumulating canvas items across frames
        self._blurred = report.state.name == "PAUSED"
        if not self._blurred and bgr is not None and camera_ok and not self._hidden:
            img = self._to_photo(bgr)
            if img is not None:
                self._photo = img
                self._canvas.create_image(0, 0, image=img, anchor="nw")
        else:
            if not self._hidden:
                self._canvas.delete("all")
                self._canvas.create_text(320, 240, text="paused / no camera", fill="white")
        if hand_landmarks and not self._blurred and not self._hidden:
            for x, y, _ in hand_landmarks:
                self._canvas.create_oval(x * 640 - 2, y * 480 - 2, x * 640 + 2, y * 480 + 2, fill="red")
        for key, value in (
            ("state", report.state.name),
            ("camera", "open" if report.camera_open else "closed"),
            ("tracking", report.tracking),
            ("hand", report.controlling_hand or "-"),
            ("pose", report.last_pose or "-"),
            ("gesture", report.last_gesture or "-"),  # pinch / double_click / right_click / swipe_* / center
            (
                "mode",
                {"scroll": "scroll", "four": "swipe", "launcher": "shortcut", "dictate": "dictation"}.get(
                    report.last_pose or "", "pointer"
                ),
            ),
            ("action", report.last_action or "-"),
            ("key", "caps held" if report.key_held else "released"),
            (
                "scroll",
                f"{report.last_scroll[0]:g},{report.last_scroll[1]:g}" if report.last_scroll else "-",
            ),
            ("suppressed", report.last_suppressed_reason or "-"),
        ):
            self._labels[key].configure(text=f"{key}: {value}")
        self._bar["value"] = report.arming_progress * 100
        self._events.delete(0, "end")
        for e in report.recent_events[-8:]:
            self._events.insert("end", f"{e.kind} {e.action or ''} {e.reason or ''}".strip())

    def _to_photo(self, bgr: Any) -> Any | None:
        try:
            from PIL import Image, ImageTk  # noqa: PLC0415
        except ImportError:
            return None
        img = Image.fromarray(bgr[:, :, ::-1])
        if img.size != (640, 480):  # skip the per-frame resize when capture already fits
            img = img.resize((640, 480))
        return ImageTk.PhotoImage(img)

    def run_forever(self) -> None:
        self._root.mainloop()
