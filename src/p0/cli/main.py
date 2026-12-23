"""
Parse the p0 command line and run one workflow.

config.yaml describes an experiment. Flags say what to do now. Each handler imports
its workflow when it runs, so help and argument errors do not wait for PyTorch.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

TEAM_POOLS = ("all", "reduced")


def _teams_build(args: argparse.Namespace) -> int:
    from p0.cli.teams import build_pool

    print(json.dumps(build_pool(args.pool), sort_keys=True))
    return 0


def _replays_fetch(args: argparse.Namespace) -> int:
    from p0.cli.replays import fetch_replays

    print(json.dumps(fetch_replays(args.limit), sort_keys=True))
    return 0


def _replays_build(args: argparse.Namespace) -> int:
    from p0.cli.replays import build_dataset, find_replays

    catalog, selected = find_replays(
        min_rating=args.min_elo,
        max_rating=args.max_elo,
        after=args.after,
        before=args.before,
        player=args.player,
    )
    result = (
        [entry.to_dict() for entry in selected]
        if args.dry_run
        else build_dataset(catalog, {entry.replay_id for entry in selected}, rebuild=args.rebuild)
    )
    print(json.dumps(result, sort_keys=True))
    return 0


def _train_bc(args: argparse.Namespace) -> int:
    from p0.training.bc_runner import train_bc
    from p0.training.config import load_config
    from p0.training.files import cancellation_signals

    config = load_config(args.config).bc
    with cancellation_signals() as cancel_requested:
        result = train_bc(config, resume=args.resume, cancel_requested=cancel_requested)
    print(json.dumps(result, sort_keys=True))
    return 0


def _train_ppo(args: argparse.Namespace) -> int:
    from p0.training.config import load_config
    from p0.training.files import cancellation_signals
    from p0.training.ppo_runner import run_training

    config = load_config(args.config).ppo
    with cancellation_signals() as cancel_requested:
        run_training(config, resume=args.resume, cancel_requested=cancel_requested)
    return 0


def _play(args: argparse.Namespace) -> int:
    from p0.cli.play import play

    return play(
        args.checkpoint,
        config_path=args.config,
        team_files=args.team,
        pool=args.pool,
        opponent=args.opponent,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="p0", description="Train and run a Champions VGC agent.")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)

    config = argparse.ArgumentParser(add_help=False)
    config.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help="default: config.yaml, or the built-in defaults without one",
    )

    teams = commands.add_parser("teams", help="prepare team pools")
    teams_commands = teams.add_subparsers(title="commands", metavar="COMMAND", required=True)
    teams_build = teams_commands.add_parser("build", help="validate team exports and build a pool")
    teams_build.add_argument(
        "pool", nargs="?", choices=TEAM_POOLS, default="all", help="folder in teams/ (default: all)"
    )
    teams_build.set_defaults(run=_teams_build)

    replays = commands.add_parser("replays", help="collect human games for behaviour cloning")
    replays_commands = replays.add_subparsers(title="commands", metavar="COMMAND", required=True)
    fetch = replays_commands.add_parser("fetch", help="download public replays")
    fetch.add_argument(
        "--limit",
        type=int,
        default=50,
        metavar="N",
        help="new games to download; linked series games can exceed it (default: 50)",
    )
    fetch.set_defaults(run=_replays_fetch)

    build = replays_commands.add_parser("build", help="turn downloaded replays into a dataset")
    build.add_argument("--min-elo", type=int, metavar="N")
    build.add_argument("--max-elo", type=int, metavar="N")
    build.add_argument("--after", metavar="DATE", help="earliest upload date, ISO-8601")
    build.add_argument("--before", metavar="DATE", help="latest upload date, ISO-8601")
    build.add_argument("--player", metavar="NAME")
    build.add_argument("--dry-run", action="store_true", help="list matching replays and stop")
    build.add_argument(
        "--rebuild",
        action="store_true",
        help="ignore cached tensors, after reconstruction or resource changes",
    )
    build.set_defaults(run=_replays_build)

    train = commands.add_parser("train", help="train a policy")
    train_commands = train.add_subparsers(title="commands", metavar="COMMAND", required=True)
    for name, run, description in (
        ("bc", _train_bc, "learn from the replay dataset"),
        ("ppo", _train_ppo, "learn from self-play"),
    ):
        trainer = train_commands.add_parser(name, parents=[config], help=description)
        trainer.add_argument(
            "--resume",
            action="store_true",
            help="continue the checkpoint in the configured output_dir",
        )
        trainer.set_defaults(run=run)

    play = commands.add_parser(
        "play", parents=[config], help="accept Showdown challenges until Ctrl-C"
    )
    play.add_argument("checkpoint", type=Path, metavar="CHECKPOINT")
    play_teams = play.add_mutually_exclusive_group()
    play_teams.add_argument(
        "--team", action="append", type=Path, metavar="FILE", help="team export; can be repeated"
    )
    play_teams.add_argument(
        "--pool", choices=TEAM_POOLS, default="all", help="built team pool (default: all)"
    )
    play.add_argument("--opponent", metavar="USER", help="only accept challenges from this user")
    play.set_defaults(run=_play)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
