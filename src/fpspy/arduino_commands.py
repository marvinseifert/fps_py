"""The commands the ESP32 stimulator firmware understands.

Transcribed from `stimuli.md` in the firmware repo (esp32_stimulator), which
is the command table generated from `src/commands.cpp`. It is kept here, in
this repo, because the GUI needs it on machines that do not have the firmware
sources checked out.

Why a table at all: a mistyped command produces no output whatsoever. The
firmware's `unrecognized()` prints "Unknown command" only for the literal
command "b", so there is no general signal for a bad command and nothing to
build an error display on. The only workable approach is to stop bad commands
being sent, by offering this list instead of a free-text field.

Keep in sync by hand when the firmware's command table changes.
"""

# Not a registered command, and so absent from stimuli.md. The firmware reads
# this byte with a raw Serial.read() inside loop_interrupt() (utils.cpp:37-42),
# which runs *during* a protocol's wait loop and sets interrupt_flag; the
# protocol loops in stimuli.cpp check that flag and bail out. Bypassing the
# command parser is exactly why it is the only command that takes effect
# immediately — everything else waits for the protocol to finish.
#
# Sent while nothing is running, it falls through to the parser instead and
# comes back as "Unknown command".
INTERRUPT = "b"

# (command, what the firmware does with it)
COMMANDS: list[tuple[str, str]] = [
    ("f", "Play a white full field flash for a configured number of cycles."),
    ("getpower", "Report the stored power of every LED, as 'Powers: p0,...,p7' in %."),
    ("ledpower", "ledpower <idx> <pct>: store LED power, idx 0=660 1=610 2=560 3=535 4=500 5=460 6=413 7=365, 8=all; pct 0-100. Applies from the next LED command."),
    ("chirp_660", "Play a frequency chirp on LED 660 (Red)."),
    ("chirp_610", "Play a frequency chirp on LED 610 (Orange)."),
    ("chirp_560", "Play a frequency chirp on LED 560 (Green-Yellow)."),
    ("chirp_530", "Play a frequency chirp on LED 535 (Green)."),
    ("chirp_500", "Play a frequency chirp on LED 500 (Cyan)."),
    ("chirp_460", "Play a frequency chirp on LED 460 (Blue)."),
    ("chirp_413", "Play a frequency chirp on LED 413 (Purple)."),
    ("chirp_365", "Play a frequency chirp on LED 365 (UV)."),
    ("chirp", "chirp [n]: play a frequency chirp on all active LEDs, n repeats (default 3)."),
    ("noise", "Play color noise at 30Hz on configured noise channels."),
    ("ternary_noise", "Play 3-level (off/grey/on) pink noise at 30Hz, one unique 15 min sequence."),
    ("bw_ternary_noise", "Like ternary_noise, but all active LEDs follow one sequence (black and white)."),
    ("scf", "scf [n]: play single chromatic full-field flashes for all LEDs sequentially, n cycles (default 5)."),
    ("wscf", "Play single chromatic full-field flashes for all LEDs sequentially with white."),
    ("scf_non_uv", "Play single chromatic full-field flashes for all LEDs except UV."),
    ("pcf", "Play pulse chromatic full-field flashes for all LEDs sequentially."),
    ("a", "Switch on all LEDs at max power for a specified interval."),
    ("off", "Switch off all LEDs."),
    ("forever", "Switch on custom LEDs continuously based on multiple serial arguments."),
    ("nflashes", "Play a flash at a given wavelength followed by one at the next lower wavelength."),
    ("csteps", "csteps [n]: play contrast steps (decreasing intensity by 10%) for all active LEDs, n repeats (default 3)."),
    ("csteps_660", "Play contrast steps for LED 660."),
    ("csteps_610", "Play contrast steps for LED 610."),
    ("csteps_560", "Play contrast steps for LED 560."),
    ("csteps_535", "Play contrast steps for LED 535."),
    ("csteps_500", "Play contrast steps for LED 500."),
    ("csteps_460", "Play contrast steps for LED 460."),
    ("csteps_413", "Play contrast steps for LED 413."),
    ("csteps_365", "Play contrast steps for LED 365."),
    ("contrast_luminance_on", "Play contrast vs luminance protocol (ON steps)."),
    ("contrast_luminance_off", "Play contrast vs luminance protocol (OFF steps)."),
    ("led_660", "Switch on LED 660."),
    ("led_610", "Switch on LED 610."),
    ("led_560", "Switch on LED 560."),
    ("led_535", "Switch on LED 535."),
    ("led_500", "Switch on LED 500."),
    ("led_460", "Switch on LED 460."),
    ("led_413", "Switch on LED 413 (420)."),
    ("led_365", "Switch on LED 365."),
    ("led_365_a_416", "Switch on LED 365 and LED 413 together."),
    ("led_460_a_560", "Switch on LED 460 and LED 560 together."),
    ("greens_on", "Switch on LED 560 and LED 535 together."),
    ("reds_on", "Switch on LED 660 and LED 610 together."),
    ("white", "Switch on all active LEDs."),
    ("O", "Switch off all LEDs."),
    ("T", "Send a fast trigger signal without console delay."),
    ("trigger_test", "Send a trigger signal with console output for testing."),
    ("t_s_on", "Enable the trigger loop state."),
    ("t_s_off", "Disable the trigger loop state."),
    (
        INTERRUPT,
        "Interrupt the running protocol. Takes effect immediately, unlike "
        "every other command.",
    ),
]

DESCRIPTIONS: dict[str, str] = dict(COMMANDS)

# The subset that only switches LEDs on or off. These are the ones that make
# sense in a colour schedule, where a command is sent between stimulus frames:
# anything that plays a protocol of its own would run against the stimulus.
COLOUR_COMMANDS: list[str] = [
    cmd for cmd, _ in COMMANDS if cmd.startswith("led_")
] + ["greens_on", "reds_on", "white", "O"]


def is_known(command: str) -> bool:
    """Whether the firmware has a handler for `command`."""
    return command in DESCRIPTIONS


def unknown_colours(colour_spec: str) -> list[str]:
    """The entries of a comma-separated colour spec the firmware would drop.

    Used to warn before a stimulus starts, since a bad colour is silently
    ignored mid-presentation and the LEDs simply never change. An entry may
    carry a power suffix ("led_610@40", see split_power); a malformed suffix
    counts as unknown too.
    """
    entries = [c.strip() for c in colour_spec.split(",") if c.strip()]
    unknown = []
    for entry in entries:
        try:
            command, _ = split_power(entry)
        except ValueError:
            unknown.append(entry)
            continue
        if not is_known(command):
            unknown.append(entry)
    return unknown


# --- LED power -------------------------------------------------------------
#
# `ledpower <idx> <pct>` stores a power for one LED of the firmware's all_leds
# array (src/led_powers.cpp), or for all of them when idx is outside 0..7.
# It only stores the value: the light changes when the next LED command runs.
# `pct` is parsed with atoi, so it must be a whole number 0-100.

# all_leds order in the firmware: index -> wavelength label.
LED_LABELS: list[str] = ["660", "610", "560", "535", "500", "460", "413", "365"]
# Any index outside 0..7 sets every LED; this is the one fpspy sends.
ALL_LEDS_INDEX = 8
POWER_COMMAND = "ledpower"
# Asks the firmware for the stored powers; it answers "Powers: p0,...,p7".
QUERY_POWER = "getpower"

# Which all_leds indices each colour command lights. Used to send the power
# for exactly the LEDs a colour command switches on.
POWER_TARGETS: dict[str, tuple[int, ...]] = {
    "led_660": (0,),
    "led_610": (1,),
    "led_560": (2,),
    "led_535": (3,),
    "led_500": (4,),
    "led_460": (5,),
    "led_413": (6,),
    "led_365": (7,),
    "led_365_a_416": (7, 6),
    "led_460_a_560": (5, 2),
    "greens_on": (2, 3),
    "reds_on": (0, 1),
    "white": (ALL_LEDS_INDEX,),
}

# A colour command without an explicit power runs at this power.
DEFAULT_POWER = 100

POWER_SEPARATOR = "@"


def split_power(entry: str) -> tuple[str, int | None]:
    """Split a colour entry into (command, power in % or None).

    "led_610@40" -> ("led_610", 40); "led_610" -> ("led_610", None).
    Raises ValueError for a power that is not a whole number 0-100, since the
    firmware would truncate or misread it without saying so.
    """
    entry = entry.strip()
    if POWER_SEPARATOR not in entry:
        return entry, None
    command, _, pct_text = entry.partition(POWER_SEPARATOR)
    pct = _parse_pct(pct_text)
    return command.strip(), pct


def _parse_pct(text: str) -> int:
    text = text.strip().rstrip("%").strip()
    try:
        pct = int(text)
    except ValueError:
        raise ValueError(
            f"LED power must be a whole number of percent, got {text!r}"
        ) from None
    if not 0 <= pct <= 100:
        raise ValueError(f"LED power must be 0-100 %, got {pct}")
    return pct


def power_command(idx: int, pct: int) -> str:
    """The firmware command that stores `pct` % for LED `idx` (8 = all)."""
    return f"{POWER_COMMAND} {idx} {pct}"


def colour_to_commands(entry: str) -> list[str]:
    """Firmware commands that show one colour entry at its power.

    A colour command that lights LEDs is always preceded by the ledpower
    command(s) for those LEDs, at the entry's power or DEFAULT_POWER. Without
    that, the LEDs would run at whatever power an earlier command left behind.
    Commands that light nothing (e.g. "O") are sent as they are.
    """
    command, pct = split_power(entry)
    targets = POWER_TARGETS.get(command)
    if targets is None:
        if pct is not None:
            raise ValueError(f"{command!r} lights no LEDs; it cannot take a power")
        return [command]
    pct = DEFAULT_POWER if pct is None else pct
    return [power_command(idx, pct) for idx in targets] + [command]


def parse_power_command(command: str) -> tuple[int, int] | None:
    """(idx, pct) for a well-formed `ledpower <idx> <pct>` command, else None."""
    parts = command.split()
    if len(parts) != 3 or parts[0] != POWER_COMMAND:
        return None
    try:
        return int(parts[1]), int(parts[2])
    except ValueError:
        return None


def power_indices(idx: int) -> list[int]:
    """The all_leds indices a ledpower index applies to."""
    if 0 <= idx < len(LED_LABELS):
        return [idx]
    return list(range(len(LED_LABELS)))
