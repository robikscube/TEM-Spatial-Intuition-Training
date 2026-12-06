# TEM Spatial Intuition Training

A Python training and evaluation wrapper around an unmodified checkout of [torch_tem](https://github.com/jbakermans/torch_tem) (pinned at commit `bf103fb` in [docker/upstream.lock.json](docker/upstream.lock.json)). It covers 4x4 compass grids, native passage access graphs, paired multi-topology cohorts, balanced sensory encodings, and anti-shortcut evaluation baselines.

## How prediction works

An external walker chooses every action; TEM predicts the next sensory cue and updates its fast Hebbian memory `M`. Evaluation scores `x_logits[2]` (the generative head `g_gen -> gen_p -> gen_x`) before observing the arrival cue `x_t`.

```text
  external walker picks a_{t-1}
                |
                v
  g_{t-1} + a_{t-1} ---> g_gen ---> query M_{t-1} ---> x_logits[2] (SCORED)
                                                            |
                                            reveal x_t <----+
                                                |
                                                v
  M_t <--- Hebbian write(p_inf, p_gen) <--- g_inf, p_inf
```

Step 0 has no prior action and is never scored. Fast memory `M` resets at the start of each episode, and training masks out first-visit losses so the model is only penalized when returning to a previously visited location.

## Training paths and scripts

The repository supports three environment wrappers over the same upstream TEM forward pass:

```text
  1. 4x4 Compass Grid         2. Native Access Graph     3. Multi-Topology
  train_tem.py                access_graph_tem.py        train_multitopology_*

  [0]--E--[1]--E--[2]             [0: exterior]          Single: 1 train graph
   |       |       |               /         \           Diverse: 96 graphs
   S       S       S         child-A       child-B       48-step full BPTT
   |       |       |            |             |              |
  [4]--E--[5]--E--[6]          [1]===cross===[2]             v
                                                         train + validation
  actions: N, E, S, W, stay   actions: parent,           + SHA-256 sealed test
                                child-A/B/C, cross
```

| Script | Role |
| :--- | :--- |
| [scripts/train_tem.py](scripts/train_tem.py) | Fits TEM on a 4x4 compass grid with unique per-node cues from the 45-token vocabulary. |
| [scripts/tem_trained_adapter.py](scripts/tem_trained_adapter.py) | Wraps upstream `Model.forward`, runs the visited-only loss mask, and exports JSON evaluation traces. |
| [scripts/access_graph_tem.py](scripts/access_graph_tem.py) | Prepares, checks, fits, and scores TEM on native passage-graph TOML configs. |
| [scripts/access_graph_worlds.py](scripts/access_graph_worlds.py) | Compiles `four-layer` and `closure-mixture` access-graph configs and validates legal transitions. |
| [scripts/score_tem_returns.py](scripts/score_tem_returns.py) | Evaluates strict pre-reveal `x_logits[2]` returns over previously uncrossed undirected passages. |
| [scripts/multitopology_graphs.py](scripts/multitopology_graphs.py) | Core 17-node, 4-layer access-graph generator and isomorphism/split utilities. |
| [scripts/multitopology_retrain_graphs.py](scripts/multitopology_retrain_graphs.py) | Generates fresh paired-study cohorts (`graphs-manifest.json`) with a SHA-256-sealed final test split. |
| [scripts/train_multitopology_retrain.py](scripts/train_multitopology_retrain.py) | Runs paired `single` vs. `diverse` training with full-episode BPTT, `inv_var_guard`, and atomic checkpoints. |
| [scripts/sensory_encoding_guardrails.py](scripts/sensory_encoding_guardrails.py) | Balances two-hot channel subsets, prevents Space Syntax leakage, and checks aliasing and whole-building splits. |
| [scripts/anti_shortcut_controls.py](scripts/anti_shortcut_controls.py) | Provides matched-entropy, persistent cue-permutation, action-ablation, and 1st-order Markov baselines. |

## Sensory encoding and evaluation guardrails

Upstream `parameters.py` compresses 45 one-hot tokens into a 10-channel two-hot code (`two_hot_table`) in reverse-lexicographic order. When an experiment uses fewer than 45 cue classes (`0..K-1`), sequential indexing leaves channels unused and creates high pairwise overlap:

```text
  Sequential 0..9 (upstream two_hot_table[:10])
  ch 0..4: [0, 0, 0, 0, 0]   <- 5 dead channels
  ch 5..9: [4, 4, 4, 4, 4]   <- 30/45 pairs collide (66.7%)

  Balanced 0..9 (BalancedCueRemapper via K_10 1-factorization)
  ch 0..9: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]  <- 0 dead, 10/45 collide (22.2%)
                                              (K <= 5: 0/10 collide, 0.0%)
```

- `sensory_encoding_guardrails.py` includes `BalancedCueRemapper`, `marginalize_factored_probs` (for decoding per-factor marginals from joint posteriors of size `<= 45`), `TrainOnlyQuantileBinner` (refuses fitting on `validation` or `test`), `aliasing_diagnostics` (corpus vs. within-building perplexity and collision multiplicity), `validate_local_sensory_schema` (rejects global Space Syntax metrics and 1-hop Control Value lookahead), `validate_cue_assignment`, and `validate_whole_building_splits`.
- `anti_shortcut_controls.py` includes `EmpiricalMarginalBaseline` (train-split probabilities and matched-entropy sampling), `permute_building_cues` (persistent within-building cue swaps that keep revisit consistency), `ablate_actions_transcript` (`zero` and `shuffled` odometry probes), `FirstOrderMarkovBaseline` (corpus-fitted and strictly causal episode-local predictors), and `score_predictions`.

## Quick start

1. Clone the pinned upstream `torch_tem` revision (never committed into this repo):

```powershell
New-Item -ItemType Directory -Force research/reference, experiments, container-runs | Out-Null
git -c core.autocrlf=false clone https://github.com/jbakermans/torch_tem.git research/reference/torch_tem
git -C research/reference/torch_tem -c core.autocrlf=false checkout --detach bf103fb32b5fdc7541ebbd95ba77a2d35d049d7c
```

2. Build the CPU Docker image and run the runtime check (zero optimizer updates):

```powershell
docker compose build cpu
docker compose run --rm cpu
```

For NVIDIA GPU support, swap `cpu` for the `cuda` service under `--profile gpu`:

```powershell
docker compose --profile gpu build cuda
docker compose --profile gpu run --rm cuda
```

3. Run a 2-step smoke fit and evaluation on the upstream 4x4 grid:

```powershell
docker compose run --rm --entrypoint python cpu /app/scripts/train_tem.py --repo /upstream --env /upstream/envs/4x4.json --device cpu --iterations 2 --batch-size 1 --rollout 2 --walk-length 8 --no-eval --out /runs/example-fit
docker compose run --rm --entrypoint python cpu /app/scripts/tem_trained_adapter.py evaluate --repo /upstream --env /upstream/envs/4x4.json --checkpoint /runs/example-fit/checkpoint.pt --params /runs/example-fit/params.pt --world both --steps 8 --out /runs/example-eval
```

4. Run the local test suites with `uv`:

```sh
uv sync --project docker --locked --extra cpu
uv run --project docker --extra cpu python -m unittest discover -s tests/training -p 'test_*.py' -v
uv run --project docker --extra cpu python -m unittest discover -s tests/training_qa -p 'test_*.py' -v
uv run --project docker --extra cpu python -m unittest discover -s tests/packaging -p 'test_*.py' -v
```

See [docs/DOCKER.md](docs/DOCKER.md) for the native access-graph and multi-topology cohort workflows.

## Repo and container boundary

Git ignores local experiment configs, run artifacts, checkpoints, and the upstream `torch_tem` checkout. Compose mounts them at runtime into a read-only container (`network_mode: none`, UID `10001`):

```text
  Host (gitignored)                    Docker Container (read-only rootfs)
  ------------------------------       -----------------------------------
  research/reference/torch_tem   --ro-> /upstream
  experiments/                   --ro-> /app/experiments
  container-runs/                <-rw-> /runs
  (optional) local layouts dir   --ro-> /app/local-layouts

  Committed source               Baked into image (/app)
  ------------------------------       -----------------------------------
  scripts/*.py, docker/*         -----> /app/scripts/, /app/docker/
```

See [docs/GIT.md](docs/GIT.md) for staging and packaging rules.

## License and upstream

No project license has been selected. Upstream `torch_tem` is maintained separately by its authors at the commit pinned in [docker/upstream.lock.json](docker/upstream.lock.json).
