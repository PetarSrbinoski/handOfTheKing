"""Glue modules must import on machines without cv2/mediapipe/tkinter/PIL."""


def test_glue_modules_import_without_runtime_deps() -> None:
    import gesture_control.app  # noqa: F401
    import gesture_control.capture  # noqa: F401
    import gesture_control.view  # noqa: F401
