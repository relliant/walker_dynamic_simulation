"""Command line for the standalone Walker simulation."""
import argparse

from . import walker


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    walker.configure(commands.add_parser('walker', help='Walker Pro in MuJoCo'))
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'walker: {exc}\n')


if __name__ == '__main__':
    main()
