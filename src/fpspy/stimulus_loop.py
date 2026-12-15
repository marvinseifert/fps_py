"""Run a stimulus loop: a CSV protocol of screen stimuli and LED protocols.

One CSV row is one step. A step is either
* a screen stimulus (an .h5 file, played by the presenters, with the LEDs
  set by the Arduino during it),
* an Arduino protocol (csteps, scf, chirp, ...), which runs on the device
  while the screen shows white, or
* a hold (e.g. grey for 30 min, black for 2 s): an LED setting kept for a
  fixed time, also with the screen white.
After every step the `between_stimuli` LED setting is applied.

CSV columns (see examples/laura_one_stimulus/stimulus_protocol_Dec_2026.csv):
    step, stimulus, file_path, repeats, duration, led_setting,
    colour_sequence, colour_change_every_frames, loader, between_stimuli
file_path may be absolute, or relative to the CSV file's folder (not to the
folder the program runs from), e.g. ../../stimuli/moving_bar_bigger.h5 for a
CSV in examples/laura_one_stimulus/.

Optional column:
    lazy_textures: yes/no (also true/false, 1/0) for .h5 stimuli. Empty
        means no, unless loader is "lazyframes". Both given and disagreeing
        is an error.

The runner (LoopRunner) never blocks. It is fed presenter replies and device
events and advanced by tick(), so the Qt panel can drive it from its poll
timer, and run_blocking() drives the same runner from a plain loop for the
CLI. Every action, every device line and every LED power change is written to
a CSV log in the output directory, next to a copy of the protocol.

Device facts this relies on (esp32_stimulator firmware):
* With trigger mode off (t_s_off), the firmware prints "finished" once after
  each command that "plays" (protocols, white, led_xxx), and reads commands
  only once a second. With trigger mode on it never prints "finished".
* A colour command sent during a screen stimulus (trigger mode on) leaves a
  "finished" pending, which is printed right after the next t_s_off. The
  runner discards device "finished" lines during a settle period after each
  screen stimulus for that reason.
* Protocols end with all LEDs off; ledpower stores a power that applies from
  the next LED command on. "O" switches the LEDs off and prints nothing.
* Bytes sent while a protocol runs are dropped, so nothing is sent to the
  device while waiting for a protocol's "finished".
"""

import csv
import dataclasses
import datetime
import json
import logging
import re
import shutil
import time
from pathlib import Path, PureWindowsPath
from typing import Callable, Optional

import fpspy.arduino_commands as arduino_commands

_logger = logging.getLogger(__name__)

# How long to discard device "finished" lines after a screen stimulus is
# stopped. The stale one is printed as soon as the firmware parses t_s_off,
# then the firmware sleeps a second; 2 s covers both.
SETTLE_S = 2.0
# How long a device command may take to report "finished" before the loop
# stops with an error. Only a safety net: the longest protocol is a few
# minutes.
DEVICE_TIMEOUT_S = 60 * 60.0

# CSV wavelength names -> firmware colour commands. The firmware's 413 nm LED
# is the "420nm" of the protocol sheets.
WAVELENGTH_COMMANDS = {
    660: "led_660",
    610: "led_610",
    560: "led_560",
    535: "led_535",
    530: "led_535",
    500: "led_500",
    460: "led_460",
    420: "led_413",
    413: "led_413",
    365: "led_365",
}

LOADERS = {"": False, "lazyframes": True}
_YES = {"yes", "y", "true", "1"}
_NO = {"no", "n", "false", "0"}

# The firmware's echo of a protocol's repeat count, printed before it starts.
_REPEATS_ECHO = re.compile(r"^Repeats:\s*(\d+)$")

REQUIRED_COLUMNS = (
    "step", "stimulus", "file_path", "repeats", "duration", "led_setting",
    "colour_sequence", "colour_change_every_frames", "loader", "between_stimuli",
)


# ---------------------------------------------------------------------------
# Actions and steps
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Action:
    """One thing the runner does. Some actions wait, see LoopRunner."""

    # "device": send a command, don't wait.
    # "device_wait": send a command, wait for the device's "finished".
    # "white_screen": show white on every window (until the next stop).
    # "play": play a stimulus, wait for it, then stop the presenters.
    # "sleep": wait `seconds`.
    # "settle": wait `seconds`, discarding stale device "finished" lines.
    kind: str
    command: Optional[str] = None
    seconds: Optional[float] = None
    play: Optional[dict] = None

    def describe(self) -> str:
        match self.kind:
            case "device":
                return f"send {self.command!r}"
            case "device_wait":
                return f"send {self.command!r}, wait for finished"
            case "white_screen":
                return "white screen"
            case "play":
                p = self.play
                text = f"play {_file_name(p['stim_path'])} x{p['loops']}"
                if p["arduino_colours"]:
                    text += f", colours {p['arduino_colours']}"
                    if p["change_logic"] > 1:
                        text += f" every {p['change_logic']} patterns"
                return text
            case "sleep":
                return f"hold {_format_seconds(self.seconds)}"
            case "settle":
                return f"settle {_format_seconds(self.seconds)}"
        return self.kind


@dataclasses.dataclass
class Step:
    """One CSV row, compiled to actions."""

    number: str
    stimulus: str
    kind: str  # "screen", "protocol" or "hold"
    summary: str
    actions: list[Action]

    def describe(self) -> str:
        return f"{self.number}. {self.stimulus}: {self.summary}"


class ProtocolError(ValueError):
    """A CSV row that cannot be turned into a step."""


def load_csv(csv_path, check_files: bool = True) -> list[Step]:
    """Read a protocol CSV and compile it to steps.

    Raises ProtocolError naming the row for anything it cannot interpret,
    before any window opens or command is sent. With `check_files`, stimulus
    files must exist.
    """
    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ProtocolError(f"{csv_path}: missing column(s) {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ProtocolError(f"{csv_path}: no steps")

    steps = []
    for line_no, row in enumerate(rows, start=2):
        row = {k: (v or "").strip() for k, v in row.items()}
        try:
            steps.append(_compile_row(row, check_files, csv_path.parent))
        except ProtocolError as e:
            raise ProtocolError(f"{csv_path}, line {line_no} (step {row['step']}): {e}")
    # Start from a known device state: trigger mode off, so "finished" is
    # printed, and nothing pending from before the loop.
    first = Step(
        number="0",
        stimulus="start",
        kind="hold",
        summary="trigger mode off, settle",
        actions=[Action("device", command="t_s_off"), Action("settle", seconds=SETTLE_S)],
    )
    return [first] + steps


def _compile_row(row: dict, check_files: bool, base_dir: Path) -> Step:
    stimulus = row["stimulus"]
    if not stimulus:
        raise ProtocolError("empty stimulus")
    repeats = _parse_int(row["repeats"] or "1", "repeats")
    between = _led_setting_actions(row["between_stimuli"]) if row["between_stimuli"] else []

    if row["file_path"]:
        kind = "screen"
        actions, summary = _screen_actions(row, repeats, check_files, base_dir)
    elif row["duration"]:
        kind = "hold"
        seconds = _parse_duration(row["duration"])
        if not row["led_setting"]:
            raise ProtocolError("a hold needs a led_setting")
        actions = (
            [Action("white_screen")]
            + _led_setting_actions(row["led_setting"])
            + [Action("sleep", seconds=seconds)]
        )
        summary = f"{row['led_setting']} for {_format_seconds(seconds)}"
    elif arduino_commands.is_known(stimulus):
        kind = "protocol"
        # Protocols flash at the stored all_leds power, so a grey set before
        # would dim them: reset to the default power first.
        command = f"{stimulus} {repeats}"
        actions = [
            Action("white_screen"),
            Action("device", command=arduino_commands.power_command(
                arduino_commands.ALL_LEDS_INDEX, arduino_commands.DEFAULT_POWER)),
            Action("device_wait", command=command),
        ]
        summary = f"device protocol {command!r}"
    else:
        raise ProtocolError(
            f"{stimulus!r} has no file_path or duration, and is not a firmware command"
        )

    if between:
        actions = actions + [Action("white_screen")] + between
        summary += f"; then {row['between_stimuli']}"
    return Step(row["step"], stimulus, kind, summary, actions)


def _resolve_path(text: str, base_dir: Path) -> Path:
    """An absolute path as it is; a relative one against the CSV's folder.

    A Windows path with a drive letter counts as absolute on every OS, so a
    rig CSV still reads (and reports the file missing) on another machine.
    """
    path = Path(text)
    if path.is_absolute() or PureWindowsPath(text).is_absolute():
        return path
    return (base_dir / path).resolve()


def _screen_actions(row: dict, repeats: int, check_files: bool, base_dir: Path):
    stim_path = _resolve_path(row["file_path"], base_dir)
    if check_files and not stim_path.exists():
        raise ProtocolError(f"stimulus file not found: {stim_path}")
    loader = row["loader"].lower()
    if loader not in LOADERS:
        raise ProtocolError(
            f"unknown loader {row['loader']!r}; known: lazyframes or empty"
        )
    lazy = LOADERS[loader]
    lazy_text = row.get("lazy_textures", "").lower()
    if lazy_text:
        if lazy_text in _YES:
            explicit = True
        elif lazy_text in _NO:
            explicit = False
        else:
            raise ProtocolError(
                f"lazy_textures must be yes or no, got {row['lazy_textures']!r}"
            )
        if loader and explicit != lazy:
            raise ProtocolError(
                f"lazy_textures={row['lazy_textures']!r} contradicts "
                f"loader={row['loader']!r}"
            )
        lazy = explicit

    setting = row["led_setting"]
    if setting.lower() == "colour loop":
        if not row["colour_sequence"]:
            raise ProtocolError("colour loop without colour_sequence")
        entries = [e for e in row["colour_sequence"].split(";") if e.strip()]
        colours = [_colour_entry(e) for e in entries]
        change_logic = _parse_int(row["colour_change_every_frames"] or "1",
                                  "colour_change_every_frames")
    elif setting:
        colours = [_colour_entry(setting)]
        change_logic = 1
    else:
        colours = []
        change_logic = 1

    if stim_path.suffix.lower() in (".h5", ".hdf5"):
        stim_config = json.dumps({"lazy_textures": lazy})
    else:
        stim_config = None
    play = dict(
        stim_path=stim_path,
        stim_config=stim_config,
        loops=repeats,
        arduino_colours=",".join(colours) or None,
        change_logic=change_logic,
    )
    summary = f"{_file_name(stim_path)} x{repeats}"
    if colours:
        summary += f", LEDs {','.join(colours)}"
        if change_logic > 1:
            summary += f" every {change_logic} patterns"
    summary += ", lazy textures" if lazy else ", all textures loaded before start"
    actions = [Action("play", play=play), Action("settle", seconds=SETTLE_S)]
    return actions, summary


def _file_name(path) -> str:
    """The file name, also for a Windows path read on another OS."""
    return re.split(r"[\\/]", str(path))[-1]


def _colour_entry(text: str) -> str:
    """One colour of the CSV ("610nm", "white (all LEDs 12%)", "led_610@40")
    as a colour entry for the presenter ("led_610@100", "white@12")."""
    text = text.strip()
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    pct = _pct(pct_match.group(1)) if pct_match else arduino_commands.DEFAULT_POWER

    m = re.match(r"^(\d+)\s*nm\b", text, re.IGNORECASE)
    if m:
        wavelength = int(m.group(1))
        if wavelength not in WAVELENGTH_COMMANDS:
            raise ProtocolError(
                f"no LED for {wavelength} nm; known: "
                + ", ".join(f"{w}nm" for w in WAVELENGTH_COMMANDS)
            )
        return f"{WAVELENGTH_COMMANDS[wavelength]}@{pct}"
    if re.match(r"^white\b", text, re.IGNORECASE):
        return f"white@{pct}"
    # A firmware colour command, optionally with "@pct".
    try:
        command, explicit = arduino_commands.split_power(text)
    except ValueError as e:
        raise ProtocolError(str(e))
    if command not in arduino_commands.POWER_TARGETS:
        raise ProtocolError(f"cannot interpret LED colour {text!r}")
    return f"{command}@{explicit if explicit is not None else pct}"


def _led_setting_actions(text: str) -> list[Action]:
    """Actions for an all-LED setting like "grey (all LEDs 50%)"."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if not m:
        raise ProtocolError(f"no percentage in LED setting {text!r}")
    pct = _pct(m.group(1))
    if pct == 0:
        # A stored power of 0 would persist into later commands; "O" doesn't.
        return [Action("device", command="O")]
    return [
        Action("device", command=arduino_commands.power_command(
            arduino_commands.ALL_LEDS_INDEX, pct)),
        Action("device_wait", command="white"),
    ]


def _pct(text: str) -> int:
    value = float(text)
    if value != int(value) or not 0 <= value <= 100:
        raise ProtocolError(
            f"LED power {text}% is not a whole number 0-100; the firmware "
            "would truncate it"
        )
    return int(value)


def _parse_int(text: str, what: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ProtocolError(f"{what} must be a whole number, got {text!r}") from None
    if value < 1:
        raise ProtocolError(f"{what} must be at least 1, got {value}")
    return value


_UNITS = {"s": 1, "sec": 1, "min": 60, "h": 3600}


def _parse_duration(text: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(s|sec|min|h)", text.strip(), re.IGNORECASE)
    if not m:
        raise ProtocolError(f"cannot read duration {text!r}; use e.g. '2 s', '5 min'")
    return float(m.group(1)) * _UNITS[m.group(2).lower()]


def _format_seconds(seconds: float) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        return f"{seconds / 60:g} min"
    return f"{seconds:g} s"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class LoopLog:
    """The run's CSV log: one row per action, device line and power change."""

    COLUMNS = ["utc_time", "perf_counter", "step", "stimulus", "event", "detail"]

    def __init__(self, path: Path):
        self.path = path
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.COLUMNS)
        self._file.flush()

    def write(self, step: Optional[Step], event: str, detail: str = ""):
        now = datetime.datetime.now(datetime.timezone.utc)
        self._writer.writerow([
            now.isoformat(timespec="milliseconds"),
            f"{time.perf_counter():.6f}",
            step.number if step else "",
            step.stimulus if step else "",
            event,
            detail,
        ])
        # Flushed every row: a crash mid-loop must not lose the record of
        # what already ran.
        self._file.flush()
        _logger.info(f"[loop] step {step.number if step else '-'} {event} {detail}")

    def close(self):
        self._file.close()


class LoopRunner:
    """Step through a stimulus loop without ever blocking.

    `client` is a fpspy.gui_client.PresenterClient (send_all,
    send_device_command, n_windows). Feed it every presenter reply with
    on_reply() and every device event with on_device(), and call tick()
    regularly; it advances as far as it can and returns.

    state: "ready", "running", "finished", "aborted" or "error".
    """

    def __init__(self, client, steps: list[Step], out_dir, csv_path=None,
                 on_change: Optional[Callable[[], None]] = None,
                 device_timeout: float = DEVICE_TIMEOUT_S):
        self.client = client
        self.steps = steps
        self.out_dir = Path(out_dir)
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.on_change = on_change
        self.device_timeout = device_timeout
        self.state = "ready"
        self.error: Optional[str] = None
        self.step_idx = 0
        self.action_idx = 0
        self.log: Optional[LoopLog] = None
        # What the current action waits for: None, "finished", "play",
        # "stopped" or "time".
        self._waiting: Optional[str] = None
        self._deadline: Optional[float] = None
        self._replied: set[int] = set()
        self._discard_finished = False
        self.started_at: Optional[float] = None

    # --- status ---------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.state == "running"

    @property
    def current_step(self) -> Optional[Step]:
        if 0 <= self.step_idx < len(self.steps):
            return self.steps[self.step_idx]
        return None

    @property
    def current_action(self) -> Optional[Action]:
        step = self.current_step
        if step is not None and 0 <= self.action_idx < len(step.actions):
            return step.actions[self.action_idx]
        return None

    def status_text(self, now: Optional[float] = None) -> str:
        now = time.perf_counter() if now is None else now
        if self.state != "running":
            return {
                "ready": "Ready",
                "finished": "Loop finished",
                "aborted": "Loop aborted",
                "error": f"Loop stopped: {self.error}",
            }[self.state]
        action = self.current_action
        text = action.describe() if action else ""
        if self._waiting == "time" and self._deadline is not None:
            text += f" ({_format_clock(max(0.0, self._deadline - now))} left)"
        elif self._waiting == "finished" and self._deadline is not None:
            elapsed = self.device_timeout - (self._deadline - now)
            text += f" ({_format_clock(elapsed)} so far)"
        return text

    # --- control --------------------------------------------------------

    def start(self):
        if self.state != "ready":
            raise RuntimeError(f"Loop already {self.state}")
        stamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        self.log = LoopLog(self.out_dir / f"stimulus_loop_{stamp}.csv")
        if self.csv_path is not None:
            copy = self.out_dir / f"stimulus_loop_{stamp}_protocol{self.csv_path.suffix}"
            shutil.copyfile(self.csv_path, copy)
            self.log.write(None, "protocol", f"{self.csv_path} (copied to {copy.name})")
        for step in self.steps:
            self.log.write(step, "planned", step.summary)
        self.state = "running"
        self.started_at = time.perf_counter()
        self.step_idx = 0
        self.action_idx = 0
        self.log.write(self.current_step, "step_start", self.current_step.summary)
        self._changed()

    def abort(self, reason: str = "aborted by user"):
        """Stop the screen and the device, and end the loop."""
        if self.state != "running":
            return
        self._halt()
        self.state = "aborted"
        self.log.write(self.current_step, "abort", reason)
        self._finish_log()

    def fail(self, message: str):
        self._halt()
        self.state = "error"
        self.error = message
        self.log.write(self.current_step, "error", message)
        _logger.error(f"Stimulus loop stopped: {message}")
        self._finish_log()

    def _halt(self):
        self.client.send_all("stop")
        # "b" interrupts a running protocol at once (it bypasses the
        # command parser); the stop already sent t_s_off, b and O.
        self.client.send_device_command(arduino_commands.INTERRUPT)
        self.client.send_device_command("O")
        self._waiting = None

    def _finish_log(self):
        if self.log is not None:
            elapsed = time.perf_counter() - (self.started_at or time.perf_counter())
            self.log.write(None, "end", f"{self.state} after {_format_clock(elapsed)}")
            self.log.close()
        self._changed()

    # --- input ----------------------------------------------------------

    def on_reply(self, reply):
        """A presenter reply (fpspy.fps_queue.Reply)."""
        if self.state != "running":
            return
        if self._waiting == "play" and reply.kind == "play_finished":
            self._replied.add(reply.sender_idx)
            if len(self._replied) == self.client.n_windows:
                self.log.write(self.current_step, "play_finished")
                # A play that ends by itself leaves trigger mode on and the
                # LEDs as they were; a stop turns both off and clears the
                # screen, the same as the panel's Stop.
                self._replied = set()
                self._waiting = "stopped"
                # The stop's t_s_off releases the stale "finished".
                self._discard_finished = True
                self.client.send_all("stop")
        elif self._waiting == "stopped" and reply.kind == "done":
            self._replied.add(reply.sender_idx)
            if len(self._replied) == self.client.n_windows:
                self._replied = set()
                self._next_action()

    def on_device(self, reply):
        """A device event from the Arduino queue."""
        if self.state != "running":
            return
        kind = reply.kind
        text = reply.payload.get("text", "")
        if kind == "arduino_trigger":
            return  # Per-frame; the count is in the panel and the recording.
        if kind.startswith("led_power"):
            self.log.write(self.current_step, kind, text)
            return
        if kind == "arduino_done":
            if self._waiting == "finished":
                self.log.write(self.current_step, "device_finished")
                self._next_action()
            elif self._discard_finished:
                self.log.write(self.current_step, "device_finished_discarded",
                               "stale, from colour commands during the stimulus")
            else:
                self.log.write(self.current_step, "device_finished_unexpected")
            return
        self.log.write(self.current_step, "device_line", text)
        self._check_repeats(text)

    def _check_repeats(self, line: str):
        """Compare the firmware's "Repeats: n" with the count that was sent.

        The firmware falls back to its default for an argument it cannot
        read, and older firmware ignores the argument altogether (and prints
        no echo), so the echo is the record of what actually ran.
        """
        m = _REPEATS_ECHO.match(line)
        action = self.current_action
        if not m or action is None or action.kind != "device_wait":
            return
        parts = action.command.split()
        if len(parts) != 2:
            return
        requested, reported = int(parts[1]), int(m.group(1))
        if requested == reported:
            self.log.write(self.current_step, "repeats_confirmed", str(reported))
        else:
            self.log.write(
                self.current_step, "repeats_mismatch",
                f"sent {requested}, device runs {reported}",
            )
            _logger.warning(
                f"Step {self.current_step.number}: sent {action.command!r}, "
                f"device reports {reported} repeats"
            )

    # --- advancing ------------------------------------------------------

    def tick(self, now: Optional[float] = None):
        """Advance as far as possible. Call regularly."""
        if self.state != "running":
            return
        now = time.perf_counter() if now is None else now
        if self._waiting in ("time", "finished") and self._deadline is not None:
            if now >= self._deadline:
                if self._waiting == "time":
                    self._next_action()
                else:
                    self.fail(
                        f"no 'finished' from the device after "
                        f"{_format_clock(self.device_timeout)}"
                    )
                    return
        while self.state == "running" and self._waiting is None:
            self._run_action(self.current_action)

    def _run_action(self, action: Action):
        step = self.current_step
        self._discard_finished = False
        self.log.write(step, "action", action.describe())
        match action.kind:
            case "device":
                self.client.send_device_command(action.command)
                self._next_action()
            case "device_wait":
                self.client.send_device_command(action.command)
                self._waiting = "finished"
                self._deadline = time.perf_counter() + self.device_timeout
            case "white_screen":
                self.client.send_all("white_screen")
                self._next_action()
            case "play":
                self._replied = set()
                self._waiting = "play"
                self._deadline = None
                self.client.send_all(
                    "play", t0=time.perf_counter(), close_after=False, **action.play
                )
            case "sleep" | "settle":
                self._waiting = "time"
                self._deadline = time.perf_counter() + action.seconds
                self._discard_finished = action.kind == "settle"
            case _:
                self.fail(f"unknown action {action.kind!r}")
                return
        self._changed()

    def _next_action(self):
        self._waiting = None
        self._deadline = None
        self.action_idx += 1
        if self.action_idx >= len(self.current_step.actions):
            self.log.write(self.current_step, "step_end")
            self.step_idx += 1
            self.action_idx = 0
            if self.step_idx >= len(self.steps):
                self.state = "finished"
                self._finish_log()
                return
            self.log.write(self.current_step, "step_start", self.current_step.summary)
        self._changed()

    def _changed(self):
        if self.on_change is not None:
            self.on_change()


def _format_clock(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def run_blocking(client, steps: list[Step], out_dir, csv_path=None,
                 poll_interval: float = 0.01) -> str:
    """Run a loop to the end from a plain (non-GUI) process.

    Returns the final state. Ctrl+C aborts the loop cleanly (screen stopped,
    device interrupted and switched off) before re-raising.
    """
    runner = LoopRunner(client, steps, out_dir, csv_path)
    runner.start()
    _logger.warning(f"Stimulus loop log: {runner.log.path}")
    try:
        while runner.running:
            for reply in client.drain_arduino():
                runner.on_device(reply)
            for reply in client.drain_replies():
                runner.on_reply(reply)
            dead = client.dead_processes()
            if dead:
                runner.fail(
                    f"presenter process exited (exit code {dead[0].exitcode})"
                )
                break
            runner.tick()
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        runner.abort("interrupted (Ctrl+C)")
        raise
    return runner.state


def total_fixed_duration(steps: list[Step]) -> float:
    """Sum of holds and settles: the part of the run time known in advance."""
    return sum(
        a.seconds for s in steps for a in s.actions if a.kind in ("sleep", "settle")
    )
