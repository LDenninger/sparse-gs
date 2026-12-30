from __future__ import annotations

import argparse
import importlib
import sys

COMMANDS = ('reduce', 'evaluate', 'benchmark')


def cli() -> None:
    """Dispatch ``sparse-gs <command> [args...]`` to ``sparse_gs.<command>``."""
    parser = argparse.ArgumentParser(prog='sparse-gs', description='Reduce and evaluate trained 3D Gaussian Splatting scenes.')
    parser.add_argument('command', choices=COMMANDS, help='run sparse-gs <command> --help for options')
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv[:2] = [f'sparse-gs {command}']
    module = importlib.import_module(f'sparse_gs.{command}')
    getattr(module, command)(**vars(module.parse_args()))


if __name__ == '__main__':
    cli()
