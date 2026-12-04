# Random Noise or Systematic Bias? Label Corruption in DPO

Course project for Stanford CS329H (Machine Learning from Human Preferences), Autumn 2026.

**Question.** At a fixed fraction of flipped preference labels, does it matter whether the
flips are random or aligned with response length? And do the KL strength β and noise-robust
losses (cDPO, rDPO) protect against the two kinds of corruption equally?

**Design.** The same preference pairs are corrupted at the same flip rate in two ways
(uniformly at random, and targeted so the longer response wins). A small language model is
then trained with DPO across β and across losses. The primary outcome is how much longer
the trained policy's generations become, relative to a clean-label run.

## Status

Code complete and unit-tested; the quickstart runs end to end on a laptop. The full grid
has not been run yet.

## Setup

Python 3.10+. On an NVIDIA RTX 50-series (Blackwell) GPU, install a PyTorch build for
CUDA 12.8 or later first (see pytorch.org), then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest            # loss, corruption-mask, log-prob and grid tests
```

## Reproduce

```bash
scripts/quickstart.sh      # ~minutes on a laptop: 0.5B model, 200 pairs, 3 runs + analysis
scripts/pilot.sh           # learning-rate pilot (clean DPO, beta=0.1, 2,000 pairs)
scripts/run_grid.sh 1      # tier 1: tests H1 (11 runs)
scripts/run_grid.sh 2 3    # tiers 2 and 3: H2 (14 runs) and H3 (22 runs)
```

Every step is idempotent: data, masks and the reference cache are built once, and runs that
already have results are skipped. `python -m dpolc.grid --tier 1 2 3 --dry-run` lists the
47 pre-registered runs. The two cDPO/rDPO clean controls are identical to clean DPO when
eps = eta = 0, so they reuse that run.

Outputs: `data/` (prepared pairs, flip masks), `runs/<run_id>/` (LoRA adapter, per-step
training log), `results/<run_id>/` (metrics, per-prompt drift, held-out margins) and
`results/analysis/` (`h1.json`, `h2.json`, `h3.json`, `runs.csv`, figures).

### On Modal

[`modal_app.py`](modal_app.py) runs everything on H100s (one GPU type for every run), up to
10 at a time. State lives on the Modal volume `dpolc`. Every run is safe to restart.

```bash
pip install modal && modal setup                     # once: sign in
modal run modal_app.py::smoke                        # tiny end-to-end check
modal run modal_app.py::grid --tiers 1 --match "dpo_b0.1_clean_*_s0"   # prepare + one timed run
modal run modal_app.py::pilot                        # learning-rate pilot, in parallel
modal run modal_app.py::grid --tiers 1,2,3           # the full grid
modal volume get dpolc results ./results             # results back here
python -m dpolc.analysis.report
```

### Several GPUs

Runs are independent, so the grid can be split across machines. Use the **same GPU type**
everywhere, because the hypotheses rest on paired comparisons between runs.

```bash
# once, on one machine: data, flip masks, reference cache and reference metrics
python -m dpolc.grid --prepare-only
# copy data/ and results/reference/ to every machine, then on machine i of n:
python -m dpolc.grid --tier 1 2 3 --shard i/n
# copy each machine's results/ back to one place and analyse
python -m dpolc.analysis.report
```

`--shard i/n` splits the selected runs round-robin, so every machine must pass the same
`--tier`/`--match` options. Copying the prepared inputs, instead of rebuilding them on each
machine, keeps the reference log-probabilities identical across shards.

## Code layout

```
configs/base.yaml             full experiment (Qwen2.5-1.5B-Instruct, N=10,000)
configs/quickstart.yaml       small laptop check; configs/pilot.yaml for the LR pilot
src/dpolc/data.py             load and filter binarised UltraFeedback; train/test/generation sets
src/dpolc/corrupt.py          nested random and length-targeted flip masks
src/dpolc/losses.py           DPO, cDPO, rDPO from margins
src/dpolc/logprobs.py         summed response log-probs under the chat template
src/dpolc/ref_cache.py        reference log-probs and generations, computed once
src/dpolc/train.py            LoRA training loop
src/dpolc/generate.py         greedy generation
src/dpolc/evaluate.py         length drift and secondary outcomes S1-S5
src/dpolc/grid.py             the pre-registered run grid, in tiers
src/dpolc/analysis/           H1-H3 tests (paired bootstrap, Holm, OLS) and figures
```

Any setting can be overridden from the command line, e.g. `--set train.lr=5e-5`.

## Data and model

[HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)
(MIT) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).
