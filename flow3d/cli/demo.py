"""flow3d demo: a page on this computer that turns a photo into a 3D file."""

import argparse
import webbrowser
from pathlib import Path

from flow3d.cli.common import add_device
from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--run", type=Path, required=True, metavar="DIR", help="a finished run")
    parser.add_argument("--port", type=int, default=7860, help="the number after the colon")
    parser.add_argument(
        "--small-memory", action="store_true", help="load one part of the model at a time"
    )
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    add_device(parser)


def run(args: argparse.Namespace) -> int:
    """Open the model, start the page, and wait for Ctrl+C."""
    from flow3d.core.pipeline import open_run
    from flow3d.serve.demo import Maker, make_server

    if not (args.run / "state.json").exists():
        raise SettingsError(f"{args.run} is not a run folder: it has no state.json")
    print("Loading the model ...", flush=True)
    maker = Maker(open_run(args.run, args.device), args.small_memory)
    try:
        server = make_server(maker, args.port)
    except OSError as problem:
        raise SettingsError(
            f"port {args.port} is not free. Try --port {args.port + 1}"
        ) from problem
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"This model knows: {', '.join(maker.kinds)}")
    print(f"Open {address} in a browser on this computer. Stop with Ctrl+C.", flush=True)
    if not args.no_open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. No photo was saved.")
    finally:
        server.server_close()
    return 0
