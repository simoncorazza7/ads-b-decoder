"""Command-line interface: `python -m adsb decode | run | synth | serve`.

Each subcommand gets its flags in the milestone that builds it, so `--help`
never advertises options that do nothing yet.
"""

import argparse
import sys
from collections.abc import Callable, Sequence

Handler = Callable[[argparse.Namespace], int]


def _not_implemented(name: str, milestone: str) -> Handler:
    def handler(args: argparse.Namespace) -> int:
        print(f"adsb {name}: not implemented yet ({milestone})", file=sys.stderr)
        return 1

    return handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m adsb",
        description="A from-scratch 1090 MHz ADS-B / Mode S decoder.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    commands = [
        ("decode", "M4", "Demodulate an IQ file and print AVR lines with decoded fields."),
        ("run", "M5", "Track aircraft and write aircraft.json."),
        ("synth", "M3", "Write a synthetic IQ file (files only; never transmits)."),
        ("serve", "M7", "Serve the web map in public/."),
    ]
    for name, milestone, help_text in commands:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(handler=_not_implemented(name, milestone))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
