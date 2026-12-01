from dataclasses import dataclass, field


@dataclass
class Detection:
    cls: int
    name: str
    conf: float
    box: tuple  # x1, y1, x2, y2 in pixels


@dataclass
class Alert:
    kind: str
    severity: str      # High | Medium | Low
    distance: str      # "very close" | "ahead" | "far"
    conf: float
    ts: float
    frame_idx: int = 0
    message: str = field(default="")
