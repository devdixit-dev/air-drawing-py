"""Settings loader/saver for the Chess Move Analyzer Assistant."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

DEFAULT_CHESS_SETTINGS_PATH: Path = Path(__file__).resolve().parent / "chess_settings.json"
VALID_INPUT_SOURCES: tuple[str, ...] = ("screen", "camera")
VALID_PLAYER_COLORS: tuple[str, ...] = ("white", "black")


@dataclass
class ChessSettings:
    """Persistent configuration stored in helium/chess_settings.json."""

    input_source: str = "screen"
    player_color: str = "white"
    board_region: tuple[int, int, int, int] | None = None
    camera_index: int = 0
    stockfish_path: str = ""
    search_depth: int = 3
    engine_time_s: float = 0.4
    poll_interval_s: float = 0.6
    auto_analyze: bool = True
    popup_always_on_top: bool = True
    show_board_diagram: bool = True
    record_session: bool = False
    recordings_dir: str = "recordings"


def parse_board_region(raw: Any) -> tuple[int, int, int, int] | None:
    """Parse (left, top, width, height) from a sequence or comma-separated string."""
    if raw is None:
        return None
    parts: list[Any]
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        parts = [p.strip() for p in cleaned.split(",")]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        return None

    if len(parts) != 4:
        return None
    try:
        left, top, width, height = (int(p) for p in parts)
    except (TypeError, ValueError):
        return None
    if left < 0 or top < 0 or width <= 0 or height <= 0:
        return None
    return (left, top, width, height)


def _positive_float(raw: Any, fallback: float, *, minimum: float = 0.05) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return fallback
    return value if value >= minimum else fallback


def _int_in_range(raw: Any, fallback: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return fallback
    return max(minimum, min(maximum, value))


def load_chess_settings(
    path: str | Path = DEFAULT_CHESS_SETTINGS_PATH,
) -> ChessSettings:
    """Load chess settings from JSON, falling back cleanly to defaults if missing/invalid."""
    defaults = ChessSettings()
    target = Path(path)
    if not target.is_file():
        return defaults
    try:
        raw_data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return defaults
    if not isinstance(raw_data, dict):
        return defaults

    source = str(raw_data.get("input_source", defaults.input_source)).strip().lower()
    if source not in VALID_INPUT_SOURCES:
        source = defaults.input_source

    color = str(raw_data.get("player_color", defaults.player_color)).strip().lower()
    if color not in VALID_PLAYER_COLORS:
        color = defaults.player_color

    recordings_dir = (
        str(raw_data.get("recordings_dir", defaults.recordings_dir)).strip()
        or defaults.recordings_dir
    )

    return ChessSettings(
        input_source=source,
        player_color=color,
        board_region=parse_board_region(raw_data.get("board_region")),
        camera_index=_int_in_range(
            raw_data.get("camera_index"), defaults.camera_index, minimum=0, maximum=16
        ),
        stockfish_path=str(raw_data.get("stockfish_path", defaults.stockfish_path)).strip(),
        search_depth=_int_in_range(
            raw_data.get("search_depth"), defaults.search_depth, minimum=1, maximum=8
        ),
        engine_time_s=_positive_float(
            raw_data.get("engine_time_s"), defaults.engine_time_s, minimum=0.05
        ),
        poll_interval_s=_positive_float(
            raw_data.get("poll_interval_s"), defaults.poll_interval_s, minimum=0.1
        ),
        auto_analyze=bool(raw_data.get("auto_analyze", defaults.auto_analyze)),
        popup_always_on_top=bool(
            raw_data.get("popup_always_on_top", defaults.popup_always_on_top)
        ),
        show_board_diagram=bool(
            raw_data.get("show_board_diagram", defaults.show_board_diagram)
        ),
        record_session=bool(raw_data.get("record_session", defaults.record_session)),
        recordings_dir=recordings_dir,
    )


def save_chess_settings(
    settings: ChessSettings,
    path: str | Path = DEFAULT_CHESS_SETTINGS_PATH,
) -> Path:
    """Persist ChessSettings to a pretty-printed JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(settings)
    if payload["board_region"] is not None:
        payload["board_region"] = list(payload["board_region"])
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target
