"""Main entry point for our use of fpspy with our 3brain setup."""

import multiprocessing as mp
import logging
import typer
from pathlib import Path
import time
from typing import Literal, Optional
import numpy as np
import fpspy.config
import fpspy.gui
import fpspy.gui_client
import fpspy.gui_qt
import fpspy.exports
import fpspy.stim
import fpspy.fps_queue
import fpspy.presentation
import fpspy.stimulus_loop
import fpspy._logging as _logging
import json

_logger = logging.getLogger(__name__)


StimType = Literal["auto", "h5", "shader"]


gui_app = typer.Typer(help="fpspy GUI. Preset visual stimuli with OpenGL.")
cli_app = typer.Typer(help="fpspy CLI. Preset visual stimuli with OpenGL.")


def _preview_h5_stim(stim_path: Path, loops: int):
    """Load and preview HDF5 stimulus, logging info."""
    info = fpspy.stim.StimArray.preview_hdf5(stim_path)
    _logger.info(
        f"Playing HDF5 stimulus (loops={loops}): "
        f"{stim_path} (version: {info['version']})"
    )
    _logger.info(info)
    return info


def _play(
    stim_path: Path,
    config_path: Optional[Path] = None,
    stim_config_path: Optional[Path] = None,
    loops: int = 1,
    delay: Optional[float] = None,
    out_dir: Optional[Path] = None,
    enable_triggers: bool = True,
    lazy_textures: bool = False,
    verbose: int = 0,
):
    """Body of the `play` command as a plain function with real defaults.

    Call this directly (e.g. from a PyCharm run/debug configuration) to bypass
    typer's CLI parsing; calling the decorated `play` directly would leave the
    typer.Option/Argument sentinel objects as parameter values.
    """
    log_level = "WARNING" if verbose == 0 else "INFO" if verbose == 1 else "DEBUG"
    _logging.setup_main_logging(log_level)

    # Validate stimulus file exists.
    if not stim_path.exists():
        _logger.error(f"Error: stimulus file not found: {stim_path}")
        raise typer.Exit(1)

    # Load configuration.
    config = fpspy.config.load_config(config_path)
    if delay is None:
        delay = fpspy.config.get_presentation_delay(config)
    if out_dir is None:
        out_dir = fpspy.config.create_outdir(config)
    _logger.info(f"{out_dir} [output dir]")

    if stim_path.suffix.lower() == ".h5":
        # Some extra features for HDF5 stimuli (TextureSequence programs).
        # They get a preview:
        _preview_h5_stim(stim_path, loops)
        # And we allow configuring lazy loading via cmdline option.
        # Of which that's the only current option, so we don't even bother with a
        # config file for now.
        stim_config = json.dumps({"lazy_textures": lazy_textures})
    else:
        # Not a TextureSequence program, so no special options. Need to load the
        # stimulus config file, if provided.
        if stim_config_path is not None:
            with stim_config_path.open("r", encoding="utf-8") as f:
                stim_config = f.read()
        else:
            stim_config = None


    # Currently, only TextureSequence takes an option (lazy_textures).

    # Create a reference time point.
    t0 = time.perf_counter()

    # Start presenter processes, and wait to finish.
    presenter_processes, cmd_queues, reply_queues, arduino_queue = (
        fpspy.presentation.start_presenter_processes(
            config, out_dir, delay, enable_triggers, log_level
        )
    )
    play_cmd = "play"
    # Create queues for inter-process communication.
    for queue in cmd_queues:
        fpspy.fps_queue.put_onto(
            queue,
            play_cmd,
            stim_path=stim_path,
            stim_config=stim_config,
            loops=loops,
            t0=t0,
            close_after=True,
        )

    for p in presenter_processes:
        p.join()

    _logger.info("Stimulus playback completed.")


@cli_app.command()
def play(
    stim_path: Path = typer.Argument(
        ...,
        help="Path to stimulus file (.h5 for precomputed, .json for shader-based)",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to the TOML configuration file. If omitted, try loading user"
        f"config from {fpspy.config.user_config_dir()}. If that fails, an "
        "bundled default is used.",
    ),
    stim_config_path: Optional[Path] = typer.Option(
        None,
        "--stim-config",
        "-s",
        help="Optional config file (arbitrary text file) for the stimulus program.",
    ),
    loops: int = typer.Option(
        1,
        "--loops",
        "-l",
        help="Number of times to loop the stimulus",
    ),
    delay: Optional[float] = typer.Option(
        None,
        "--delay",
        "-d",
        help="Delay before starting the stimulus presentation (in seconds)",
    ),
    out_dir: Optional[Path] = typer.Option(
        None,
        "--out-dir",
        "-o",
        help=(
            "Directory to save logs and output data. If omitted, use "
            f"{fpspy.config.default_log_dir()}/<timestamp>/."
        ),
    ),
    enable_triggers: bool = typer.Option(
        True,
        "--triggers/--no-triggers",
        help="Enable Arduino triggers during presentation.",
    ),
    lazy_textures: bool = typer.Option(
        False,
        "--lazy-textures/--no-lazy-textures",
        help=(
            "Whether to lazy load texture, or create all textures before starting. This "
            "option only applies to TextureSequence shader programs."
        )
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    ),
):
    """Run a stimulus from the command line without the GUI."""
    _play(
        stim_path,
        config_path,
        stim_config_path,
        loops,
        delay,
        out_dir,
        enable_triggers,
        lazy_textures,
        verbose,
    )


def _loop(
    protocol_path: Path,
    config_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    enable_triggers: bool = True,
    dry_run: bool = False,
    verbose: int = 0,
):
    """Body of the `loop` command; callable directly, like _play."""
    log_level = "WARNING" if verbose == 0 else "INFO" if verbose == 1 else "DEBUG"
    _logging.setup_main_logging(log_level)

    try:
        steps = fpspy.stimulus_loop.load_csv(protocol_path, check_files=not dry_run)
    except (OSError, fpspy.stimulus_loop.ProtocolError) as e:
        _logger.error(f"Error: {e}")
        raise typer.Exit(1)
    if dry_run:
        for step in steps:
            print(step.describe())
            for action in step.actions:
                print(f"    {action.describe()}")
        fixed = fpspy.stimulus_loop.total_fixed_duration(steps)
        print(
            f"{len(steps)} steps. Holds and settles: {fixed / 60:.1f} min; "
            "stimuli and device protocols add to that."
        )
        return

    needs_device = any(
        a.kind == "device_wait" for step in steps for a in step.actions
    )
    if needs_device and not enable_triggers:
        _logger.error(
            "Error: this loop waits for the Arduino's 'finished', and "
            "--no-triggers disables the Arduino. Use --dry-run to check a "
            "protocol without a device."
        )
        raise typer.Exit(1)

    config = fpspy.config.load_config(config_path)
    delay = fpspy.config.get_presentation_delay(config)
    if out_dir is None:
        out_dir = fpspy.config.create_outdir(config)
    _logger.info(f"{out_dir} [output dir]")

    client = fpspy.gui_client.PresenterClient.start(
        config, out_dir, delay, enable_triggers, log_level
    )
    try:
        state = fpspy.stimulus_loop.run_blocking(
            client, steps, out_dir, csv_path=protocol_path
        )
    finally:
        client.shutdown()
    _logger.warning(f"Stimulus loop {state}. Output: {out_dir}")
    if state != "finished":
        raise typer.Exit(1)


@cli_app.command()
def loop(
    protocol_path: Path = typer.Argument(
        ...,
        help="Stimulus loop protocol (.csv): one row per screen stimulus, device "
        "protocol or hold.",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to the TOML configuration file. If omitted, try loading user"
        f"config from {fpspy.config.user_config_dir()}. If that fails, an "
        "bundled default is used.",
    ),
    out_dir: Optional[Path] = typer.Option(
        None,
        "--out-dir",
        "-o",
        help=(
            "Directory to save logs and output data. If omitted, use "
            f"{fpspy.config.default_log_dir()}/<timestamp>/."
        ),
    ),
    enable_triggers: bool = typer.Option(
        True,
        "--triggers/--no-triggers",
        help="Enable the Arduino. A loop with device steps needs it.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the steps and their actions, then exit. Opens no window.",
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    ),
):
    """Run a stimulus loop protocol (.csv) from start to end."""
    _loop(protocol_path, config_path, out_dir, enable_triggers, dry_run, verbose)


@cli_app.command()
def export(
    stim_path: Path = typer.Argument(
        ...,
        help="Path to stimulus file (.py for shader-based)",
    ),
    stim_config_path: Optional[Path] = typer.Option(
        None,
        "--stim-config",
        "-s",
        help="Optional config file (arbitrary text file) for the stimulus program.",
    ),
    out_path: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help=(
            "Path to save the exported stimulus .npy file. If omitted, use "
            "<stimulus_filename>_exported.h5"
        ),
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to the TOML configuration file. If omitted, try loading user"
        f"config from {fpspy.config.user_config_dir()}. If that fails, an "
        "bundled default is used.",
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    ),
):
    """Render a stimulus to numpy arrays using offscreen GPU rendering."""
    log_level = "WARNING" if verbose == 0 else "INFO" if verbose == 1 else "DEBUG"
    _logging.setup_main_logging(log_level)

    if out_path is None:
        out_path = stim_path.with_name(stim_path.stem + "_exported.h5")
    _logger.info(f"Exporting stimulus as fpspy.stim.ArrayStim to: {out_path}")
    if not stim_path.exists():
        _logger.error(f"Error: stimulus file not found: {stim_path}")
        raise typer.Exit(1)

    # Load configuration.
    config = fpspy.config.load_config(config_path)
    if stim_config_path is not None:
        with stim_config_path.open("r", encoding="utf-8") as f:
            stim_config = f.read()
    else:
        stim_config = None
    prog = fpspy.stim.create_program(stim_path, stim_config)
    stim = fpspy.exports.export(prog, config)
    stim.write_hdf5(out_path)


@gui_app.command()
def gui(
    config_path: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to the TOML configuration file. If omitted, try loading user"
        f"config from {fpspy.config.user_config_dir()}. If that fails, an "
        "bundled default is used.",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        "-o",
        help=(
            "Directory to save logs and output data. If omitted, use "
            f"{fpspy.config.default_log_dir()}."
        ),
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    ),
):
    log_level = "WARNING" if verbose == 0 else "INFO" if verbose == 1 else "DEBUG"
    _logging.setup_main_logging(log_level)

    config = fpspy.config.load_config(config_path)
    delay = fpspy.config.get_presentation_delay(config)
    out_dir = fpspy.config.create_outdir(config)

    # Start presenter processes.
    presenter_processes, cmd_queues, reply_queues, arduino_queue = (
        fpspy.presentation.start_presenter_processes(
            config, out_dir, delay, True, log_level
        )
    )

    # Start GUI process.
    # NOTE: gui.py has not been ported to the per-presenter reply queues yet
    # (it is due to be rewritten), so it is still handed a single queue here.
    n_windows = len(config["windows"])
    gui_process = mp.Process(
        target=fpspy.gui.tkinter_app,
        args=(config, cmd_queues, arduino_queue, reply_queues[0], n_windows),
    )
    gui_process.start()

    # Wait for all processes to finish.
    for p in [gui_process] + presenter_processes:
        p.join()


def _panel(
    config_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    enable_triggers: bool = True,
    verbose: int = 0,
):
    """Body of the `panel` command as a plain function with real defaults.

    Same reason as _play: call this directly (e.g. from a PyCharm run/debug
    configuration) to bypass typer's CLI parsing. Calling the decorated
    `panel` would leave the typer.Option sentinels as parameter values.
    """
    log_level = "WARNING" if verbose == 0 else "INFO" if verbose == 1 else "DEBUG"
    _logging.setup_main_logging(log_level)

    config = fpspy.config.load_config(config_path)
    delay = fpspy.config.get_presentation_delay(config)
    if out_dir is None:
        out_dir = fpspy.config.create_outdir(config)
    _logger.info(f"{out_dir} [output dir]")

    client = fpspy.gui_client.PresenterClient.start(
        config, out_dir, delay, enable_triggers, log_level
    )
    # The panel runs in the main process: it owns the queues directly, so
    # there is nothing to forward, and Qt gets the process's main thread.
    # PresenterClient.shutdown() runs from the panel's closeEvent.
    fpspy.gui_qt.qt_app(client, config, config_path)


@gui_app.command()
def panel(
    config_path: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to the TOML configuration file. If omitted, try loading user"
        f"config from {fpspy.config.user_config_dir()}. If that fails, an "
        "bundled default is used.",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        "-o",
        help=(
            "Directory to save logs and output data. If omitted, use "
            f"{fpspy.config.default_log_dir()}."
        ),
    ),
    enable_triggers: bool = typer.Option(
        True,
        "--triggers/--no-triggers",
        help="Enable Arduino triggers during presentation.",
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    ),
):
    """Qt instrument panel. The replacement for the tkinter `gui` command."""
    _panel(config_path, out_dir, enable_triggers, verbose)


def run_gui():
    gui_app()


def run_cli():
    cli_app()




if __name__ == "__main__":
    #_play(Path("/home/mawa/.local/share/fpspy/test.h5"), verbose=2, lazy_textures=False, enable_triggers=True)
    _panel(verbose=2)