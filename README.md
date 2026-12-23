# p0: Reinforcement Learning for Pokémon VGC

`p0` trains Pokémon VGC agents through self-play on Pokémon Showdown. It supports
Champions best-of-three (Bo3) battles with open team sheets (OTS), optional
behaviour cloning (BC) from public replays, and PPO training from scratch or a BC policy.
You can evaluate checkpoints against baseline bots or run them as Showdown players.

This is a research project. GPU validation is deferred, and the current model's
playing strength and training throughput have not been measured.

## Getting started

You need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/),
Python 3.13 or newer, and Node.js with npm. The pinned Showdown version requires
Node.js 22.18 or newer. Training uses POSIX file locks on Linux or macOS.
Install [rustup](https://rustup.rs/) and a native C linker before syncing.
Pikapro builds from source with upstream's Rust 1.94.1 toolchain. The first
sync needs network access to fetch the Git revision and build dependencies.

```bash
git clone https://github.com/akkshay0107/p0.git
cd p0
git submodule update --init --recursive
uv python install 3.13
uv sync --extra cpu
bash scripts/init-data.sh
cp config.example.yaml config.yaml
```

For a CUDA machine, replace `uv sync --extra cpu` with `uv sync --extra cuda`.
The two extras are mutually exclusive. Run the commands below from the repository root.

After pulling changes, run `git submodule update --init --recursive`, `uv sync --extra cpu`
and `bash scripts/init-data.sh` with training stopped. The script installs and builds
Showdown, generates the local JSON resources for `FORMAT`, and validates coverage
and protocol support. It initializes an empty Stat Point spread table so p0 uses
its move-category estimates. Once both M-D usage exports are available, run
`uv run p0-build-spreads --month 2026-12 --fetch` after initialization to use
empirical priors. Exports are cached under `data/raw/usage/<month>/`.
If generation fails, rerun the script before training. Generated JSON is ignored
by Git. Team exports and corpus builds remain separate inputs.

### Train from scratch

Add your own six-Pokémon Showdown team exports (`.txt`) to `teams/all/`.
The pinned Showdown parser reads these files during corpus construction.
Teams must be legal for Champions VGC Regulation M-D. Team files and generated
corpus manifests are local inputs and are not included in the repository.

Review [config.example.yaml](config.example.yaml) and adjust your `config.yaml`,
particularly `ppo.n_envs` and the training budget. Then build the pool and train:

```bash
uv run p0-corpus build --input teams/all
uv run p0-train
```

By default, training starts from random weights and manages its own Showdown servers.
It writes everything to `artifacts/runs/ppo/`: the checkpoint `ppo_checkpoint.pt`,
metrics, and TensorBoard logs. Set `ppo.output_dir` to an empty folder for a new run.

Both self-play seats sample teams from the built corpus in `teams/all/`. Training,
evaluation, and pool-based live play read only the built corpus, so rebuild it after
adding or changing team exports. A corpus built by an older version must be rebuilt.

To fine-tune on a smaller set, supply exports in `teams/reduced/`, build it with
`p0-corpus build --input teams/reduced`, and run `p0-train --reduced`. One seat then
samples from `teams/reduced/` and the other still samples from `teams/all/`; both
seats contribute gradients. The reduced pool is optional.

Each PPO update collects `ppo.rollout_steps` rounds per worker. A round starts
when both players can choose and includes any retries and one-sided replacements
before the next joint request or game end. Games and series continue across
updates. Only new accepted decisions contribute to the loss. The last scheduled
update finishes the series in progress. A simulator cap during a wait stops
training because the waiting player has no new position to score.

`acting_decisions` counts new player choices and `games_finished` counts games
including caps. Game length and timeout metrics appear only when games end.
A checkpoint restores training state. Restarting creates fresh battles and
does not replay the uncommitted part of an interrupted rollout.

One optimizer step averages the loss over all new decisions in a window.
`ppo.batch_size` groups player fragments for running KL checks. Before the
first step, replay must reproduce the saved probabilities and values. A
proposal over the KL limit gets a smaller step on the first pass or ends
further passes after a successful step. `post_step_peak_kl` reports the
largest accepted running KL and `step_halvings` the final accepted reduction
from the scheduled step. Training fails if no step succeeds.

Set `ppo.resume_checkpoint` in `config.yaml` to resume a training checkpoint,
or `ppo.initial_policy_checkpoint` to start a new run from policy weights.
These settings are mutually exclusive. Resume restores the weights, optimizer state,
progress and (for PPO) the magnet; the current `config.yaml` supplies every setting, so
a resumed run can change them. Resume is not bit-for-bit: random state is not saved,
PPO starts new series, and BC repeats the interrupted epoch. Ctrl-C saves a checkpoint
after the PPO update in progress finishes. A run that resumes its own checkpoint keeps
writing to the same output; any other run needs an output directory without a
checkpoint or `metrics.jsonl`. Metrics are appended to `metrics.jsonl` and TensorBoard.

## Other workflows

### Pretrain from replays

BC is optional. Collect complete linked Bo3 OTS series, compile them, and split
by series so games from one series do not cross train/validation/test boundaries:

```bash
uv run p0-replays scrape --limit-games 50
uv run p0-replays build-shards
```

Reconstruction takes the public log and open sheets. For Illusion, it uses
Pikapro's channel tracker to keep each opponent display separate until the
reveal. p0 infers decision boundaries and preserves exact, partial and unknown
choices. If more than 64 joint actions fit the evidence, the label is unknown
and contributes no policy loss. A game with no decisions disqualifies its
linked series. Rebuilding shards and training BC run offline.

`build-shards` publishes a dataset folder holding `manifest.json` and `splits.json`,
and prints the `manifest_path`. Use `create-splits` only when you intentionally want to
change assignments. BC trains on the newest dataset in `bc.dataset_dir`, which defaults
to the `build-shards` output folder, so no path needs to be copied into `config.yaml`.
To train on an older dataset, set `bc.dataset_dir` to its `<dataset-uuid>` folder.

```bash
uv run p0-bc train
```

BC shuffles whole series by seed and epoch. Workers load series in parallel.
The trainer groups complete game perspectives up to the first game boundary at
or beyond `bc.batch_decisions` and keeps the final partial group. Changing the
worker count preserves update order. A resumed run uses the current learning
rate and restores Adam's moments.

Validation runs after each epoch. Use `uv run p0-bc train --evaluate-initial`
to also measure the whole training split before the first update. Otherwise
`initial_training` in the result is null. If export is interrupted, resume
`bc_latest_training.pt` in the same output directory to recover the committed
epoch's best policy and metrics.

The best BC policy is saved to `artifacts/checkpoints/bc/bc_best_policy.pt` by default.
Set `ppo.initial_policy_checkpoint` to that file before starting PPO.

Replays are recorded once by Showdown ID in a JSONL catalog. Each scrape's
`--limit-games` is a soft cap for new games; fetching linked siblings can take the
count over the cap so a discovered series stays together. Later queries can extend
the same cache.
Use `p0-replays list --min-elo 1500 --after 2026-01-01 --player Alice` to inspect
matches. The same filters work on `build-shards`; selecting a game includes its
known series siblings so games from one series stay together.

Compiled series get UUID filenames. Repeating a build reuses existing tensors;
adding a game to a series rebuilds that series. The cache does not fingerprint
reconstruction code, replay bodies kept under the same ID, spread estimates, or
dex/resource data used to build observations. If your dex predates Slow Start
support, regenerate it with the initialization steps above. After any of these
changes, run `uv run p0-replays build-shards --force-reconstruct` to retry
cached rejections and rebuild observations. Previous snapshots are preserved.
A new publication can reshuffle split assignments even with the same seed.
Pin `bc.dataset_dir` to the original dataset folder to continue the same experiment.
BC checkpoints remember the split of each series and replay across publications.
Resume and evaluation reject conflicting assignments. An older training checkpoint
without that history requires the original dataset and split for resume.
A compatible new publication starts a new best-policy selection because the
validation scores may no longer be comparable. No replay or tensor checksums are computed.

Checkpoints contain one runtime compatibility record: vocabulary mappings and
`MODEL_ENCODING_VERSION` define the major identity; dex data defines the minor
identity. A major mismatch rejects loading. A dex-only mismatch warns and allows
loading. Bump `MODEL_ENCODING_VERSION` when observation/action meanings change
without changing their tensor shapes. PyTorch validates weight names and shapes.

Old shard, corpus, and checkpoint schemas are deliberately unsupported. Rebuild
corpora with `p0-corpus build`, rebuild shards from cached replay bodies, and start
new checkpoints. The raw replay bodies can be kept; rebuild the JSONL catalog from
those bodies by removing the old index and running `p0-replays scrape`.

### Train with Pikapro (experimental)

Use a separate `ppo.output_dir` for the native run. To start with existing weights,
set `ppo.initial_policy_checkpoint`. For a short CPU check, start with
`ppo.n_envs: 1` and `ppo.rollout_steps: 24`. Use Ctrl-C after the first metrics
entry to save, then switch to `ppo.resume_checkpoint` to continue.

```bash
uv run p0-train --pikapro
```

Pass `--pikapro` on each invocation, including resume. It works with `--reduced`.
With built resources and a packed team corpus, native training runs in process
without starting Showdown servers. Each seat gets its own Pikapro player view,
private request, visible events and the opponent's open sheet.

Showdown remains the default for training and hosts live play and evaluation.
These paths use Pikapro's WebSocket client with a separate connection per player.
Both training backends use the same p0 encoder, collector and PPO update.
Training, resource generation and tests run without poke-env.

Use the [locked Pikapro revision](pyproject.toml) for the Flash Fire fix.
The release wheel reports the same version but lacks that fix.
A [Commander targeting discrepancy](tests/migration/fixtures/commander.md)
affects visible events and can change HP on this revision.

### Evaluate or play a checkpoint

Evaluate against a baseline on a server managed by p0:

```bash
uv run p0-eval --checkpoint artifacts/runs/ppo/ppo_checkpoint.pt --opponent random
```

The default report is `artifacts/eval/evaluation_report.json`. Use `--help` for other
baselines, checkpoint opponents, and evaluation settings. Each episode is a
Bo3 series scored by the parent room. Reports identify the baseline provider.
Pikapro's max-power and heuristic bots can Mega Evolve. Compare scores using
the same provider and revision.

`p0-play` connects to an existing server. For local play, start Showdown in a separate
terminal from `pokemon-showdown/`:

```bash
node pokemon-showdown start --skip-build --no-security 8000
```

Then, from the p0 repository root:

```bash
SHOWDOWN_USERNAME=MyBot uv run p0-play \
  --checkpoint artifacts/runs/ppo/ppo_checkpoint.pt \
  --team-pool all
```

Challenge `MyBot` in the Champions Bo3 format selected by `scripts/init-data.sh`.
The `--no-security` setup is for local use. Leave `SHOWDOWN_PASSWORD` unset.
Password login requires both `bot.websocket_url` and `bot.authentication_url`
in `config.yaml` and `SHOWDOWN_PASSWORD` in the environment. Use WSS and
HTTPS outside loopback. The pinned Pikapro client refuses connections to
`psim.us` and `pokemonshowdown.com`, including their subdomains. Sampling
(`--top-p`), random initialization (`--allow-random-init`), and logging (`--log-level`)
are `p0-play` flags; `p0-play --help` lists every per-run choice.

An older local `config.yaml` no longer loads: any setting that is not in
[config.example.yaml](config.example.yaml) is rejected by name. Copy the example file
again and reapply your values. Values that are no longer settings are fixed in
`src/p0/training/config.py`, and `p0-eval` takes its options as flags only.

## Code and development

The policy encodes the board and recent battle events, reads a 48-decision history
and prior-game summaries, and selects the two actions in sequence with legality masks.
PPO runs the policy on both sides and regularizes it toward a frozen copy that is
refreshed periodically.

- [Configuration](config.example.yaml): training, paths, team pools, the bot, and BC.
- [Model](src/p0/model/): [model dimensions](src/p0/model/config.py) and
  [tensor layout constants](src/p0/model/architecture_contract.py).
- [Model compatibility](src/p0/contracts.py): the vocabulary/encoding major identity
  and dex minor identity.
- [Command-line entry points](src/p0/cli/): run each command with `--help` for options.

From the repository root:

```bash
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run pyright
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q -m migration
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q --basetemp .agents/scratch/pytest
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 P0_STRESS_GAME_COUNT=50 P0_STRESS_CONCURRENCY=1 uv run pytest -q -m heavy --basetemp .agents/scratch/pytest
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q -m stress
git diff --check
uv build
```

The [migration suite](tests/migration/) needs the built Showdown simulator
but no server. It checks Pikapro against pinned Showdown for battle mechanics
and [frozen p0 decisions](tests/migration/fixtures/decisions.npz) from
`5166934` for checkpoint compatibility. It also tests native PPO training
and resume. The [replay fixtures](tests/migration/fixtures/replay.md) pair
public logs with accepted orders and check linked series through shard building,
CPU BC training and checkpoint evaluation. A fresh process blocks poke-env,
resumes BC and initializes native PPO from the best BC policy. Run those
checks separately with

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q -m migration \
  tests/migration/test_public_replay.py tests/migration/test_replay_mechanics.py \
  tests/migration/test_replay_bc.py
```

Use fresh teams, seeds and series for blind comparisons.

The default and heavy suites must pass before a commit. Integration tests need Node.js,
the Showdown submodule and dependencies, and loopback sockets. The default run excludes
heavy, stress, migration, network, and GPU tests. Keep the heavy replay workload at 50 games or
fewer per run. GPU checks are deferred; CPU passes do not validate CUDA execution.
The heavy suite exercises default Showdown PPO and checkpoint resume with
`--reduced`. It also tests live play on loopback, including a three-game series
with signed login, throttling, a rejected order and both players' histories.
The migration suite compares both private Showdown streams with frozen decisions
and checks the terminal boards used for series memory.
On a memory-limited machine, run heavy files separately and reduce the
`P0_STRESS_*` workload settings.

With training and servers stopped, `bash scripts/cleanup.sh --dry-run` previews
cache, bytecode, and server-log cleanup; omit `--dry-run` to remove them. Runs,
checkpoints, data, configuration, dependencies, and scratch research data are preserved.

## About

This was initially a club project in Machine Learning @ Purdue. The original goal at the time was to create an MCTS based agent to play VGC (back when Reg H 2.0 was active in S/V). Unfortunately, building an MCTS agent required building a simulator from scratch due to how the official showdown server is implemented, which was too tedious a task.

We then pivoted to a model free approach, using small language models (TinyBERT) as the "context layer" for the policy to make decisions on top of. A lot of model free attempts at creating professional level RL bots (OpenAI Five, AlphaStar) relied on having a lot of expert data to bootstrap their model's behaviour after which self play RL was employed. We wanted to test if a model free approach could actually reach professional level play without having the prior expert data (like AlphaZero). The decision to try it out on a smaller minigame of teams was made due to the fact that getting a top level bot that plays pokemon generally would be out of budget for us as a student group. On training the model (v1) for ~11.5M steps of gameplay (thank you Concrete Engine for sponsoring this!), the results were quite average and I would estimate it to be ~1200 elo in Bo1 formats. I suspect that this is probably because TinyBERT was not good at providing the context needed for choosing moves but I cannot be sure.

With the release of Pokemon Champions, I thought it might be a good idea to revisit this by building the entire stack (vocab, tokenizer, encoder) from scratch similar to how VGC-Bench and Metamon built it. The current main branch tracks this new model and training loop that attempts to fix some of the issues from v1.

I also plan on hopefully releasing a larger article detailing the rationale behind a lot of the choices made in v1 and v2, explaining the failures, and current architecture. In the meanwhile, if you want to know more, feel free to reach out and contact me.

## References

This project was heavily inspired by the work of the devs behind the following repos, and in several cases, components of their source code were adapted or utilized as foundations for this engine. I am deeply grateful to them.

- [poke-env](https://github.com/hsahovic/poke-env)
- [Pokemon Showdown](https://github.com/smogon/pokemon-showdown)
- [VGC Bench](https://github.com/cameronangliss/VGC-Bench)
- [Metamon](https://github.com/UT-Austin-RPL/metamon)
- [Foul Play](https://github.com/pmariglia/foul-play)

## Contributing

Contributions are very welcome! If you are interested in this project, have any feedback or queries, want to help implement new features, or can provide resources to train larger models, please reach out or open an issue on GitHub.

For bugs and questions, [open an issue](https://github.com/akkshay0107/p0/issues).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
Also see [Pokemon Showdown](https://github.com/smogon/pokemon-showdown) for the license of the included submodule.
