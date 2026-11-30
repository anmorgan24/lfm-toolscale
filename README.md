# lfm-toolscale

Code and results for a comparison of two small models as their tool catalog grows
from 18 to 108 tools: [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B), a
hybrid model in which only 6 of 24 layers attend over the whole prompt, and
[MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B), a standard transformer with
about 2.5 billion parameters. The experiment measures accuracy, the kinds of mistakes
each model makes, speed and memory on a laptop CPU, and whether retrieving tools
through a search step helps.

This is one controlled measurement of one catalog, not a general benchmark: 18 core
tools from a phone-assistant dataset, two models at 4-bit quantization, and
single-turn requests. The cost results depend mostly on architecture and should carry
over to other tool lists. The accuracy figures belong to these tools, and the harness
can be rerun on other catalogs (see [Using your own tools](#using-your-own-tools)).

## Findings

**LFM3's design keeps long tool lists cheap.** From 18 to 108 tools, LFM3 keeps 86% of
its prompt processing speed and 54% of its generation speed on a laptop CPU; MiniCPM5
keeps 64% and 36%. Measured KV cache growth (12.4 and 41.9 KB per prompt token)
matches what the layer layouts predict (12 and 42 KB).

![LFM3 layer layout](figures/fig1_lfm3_layer_layout.svg)

![Speed relative to 18 tools](figures/fig2_speed_relative.png)

**Both models lose accuracy, but rarely to lookalike tools.** Accuracy falls from
87.2% to 74.1% for LFM3 and from 88.0% to 67.9% for MiniCPM5. When a model picks the
wrong tool, it is usually a related read-only lookup rather than a similar-looking
tool: asked to delete an alarm at 108 tools, both models call `list_alarms` on all 12
requests, and LFM3 does so in every catalog that includes it. At a fixed catalog size, accuracy varies by up to 8 points depending on
which tools are present. Given the lookup's result and one more turn, LFM3 completes
the action on 15 of 18 requests and MiniCPM5 on 19 of 34. Removing each request's
labeled lookalike trap had no measurable effect.

![What went wrong at 18 and 108 tools](figures/fig4_failures_by_type.png)

**The models rarely search for tools on their own, but searching in the harness
works.** Given a search tool, neither model searched on more than 32 of 274 requests.
When the harness searches with the user's request and adds the found tools to the
model's tool list, accuracy matches the full 108-tool catalog (76.3% and 73.7%,
against 74.1% and 67.9%) at about a quarter of the time per request. In LFM3's own
deferred-tools format, which returns the definitions inside the search result, it
scores 62.4%.

![Deferred tools: accuracy and time per request](figures/fig5_deferred_tools.png)

These accuracy numbers aren't directly comparable with Liquid's published results:
the requests here are English only, limited to the core tools, and 38% lookalikes.
Intervals, paired comparisons, and limitations are in the article and in
`results/*/summary.csv`.

## How the experiment works

- **Requests:** 274 English requests from Liquid's
  [phone-assistant-tools](https://huggingface.co/datasets/LiquidAI/phone-assistant-tools)
  dataset: 233 whose gold calls use a fixed core of 18 tools, and 41 that need no
  tool. Because the core was chosen for tools with lookalikes, 103 requests (38%) are
  lookalike requests. The same requests run in every condition.
- **Catalogs:** the core grows to 36, 72, and 108 tools. The 36 and 72-tool catalogs
  are built three times, each adding the remaining tools in a different random order,
  to separate catalog size from the effect of specific tools.
- **Conditions:** all tools in context; deferred tools, where the model decides
  whether to search; harness search, where the harness searches with the user's
  request (in LFM3's own deferred format, and with found tools added to the tool
  list); a trap-removed catalog for lookalike requests; and a follow-up turn after a
  lookup, using a simplified tool result.
- **Decoding:** greedy, reasoning off, 512-token limit, with Liquid's system prompt
  and tool order, as in Liquid's notebook evaluation of this dataset.
- **Scoring:** each output gets one label (`correct`, `substituted_call`,
  `spurious_call`, `no_call`, and others), and substitutions are split into lookups,
  labeled traps, other lookalikes, and unrelated tools. Confidence intervals resample
  by gold tool, since requests for the same tool are close paraphrases.
- **Machines:** accuracy on a GPU, latency and memory on an Intel MacBook Pro CPU. On
  300 requests run on both, the machines made identical calls 96.3% of the time and
  gave the same label 98.0% of the time.
- **Tracking:** each condition is also logged as an experiment in
  [Opik](https://github.com/comet-ml/opik), with the labels and substitution kinds as
  metrics, which makes it easy to compare conditions side by side and open individual
  requests.

## Repo layout

```
data/       evaluation set, catalogs, lookalike groups, trap labels
src/        prompt building, llama-server client, deferred tools, scoring
scripts/    build the experiment, run cells, score, measure memory, draw figures
results/    raw outputs as <machine>/<model>/<cell>_<sample>_greedy.jsonl, plus
            summary.csv per machine and server logs; archive/ holds a first
            deferred-tools run whose instructions conflicted with the system prompt
figures/    figures for the article
```

## Setup

Python 3.11 or newer.

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/build_experiment.py   # catalogs, evaluation set, trap-removed catalogs
```

Models (not included):

```bash
hf download LiquidAI/LFM3-1.7B-GGUF --include "LFM3-1.7B-Q4_K_M.gguf" --local-dir ~/models
hf download openbmb/MiniCPM5-2B-GGUF --include "MiniCPM5-2B-Q4_K_M.gguf" --local-dir ~/models
```

## Inference setup

Models run with [llama.cpp](https://github.com/ggml-org/llama.cpp). The results were
produced with commit `c406f4367` (build 12555); older builds may not support LFM3.

```bash
cd ~ && git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout c406f4367
# CPU (latency and memory runs). Metal is off so a Mac uses its CPU like any laptop;
# OpenMP was off on the test machine because of a library mismatch, and is optional.
cmake -B build -DGGML_METAL=OFF -DGGML_OPENMP=OFF
# GPU (accuracy runs), as built for the results: CUDA on, flash attention off.
# cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA=OFF
cmake --build build --config Release -j --target llama-server
```

## Running

`scripts/run_all.sh` starts a server for each model, runs a list of cells, and stops
it. Outputs are saved per request, and an interrupted run resumes where it stopped.
It looks for `llama-server` in `~/llama.cpp/build/bin/` and the models in `~/models`;
set `LLAMA` and `MODELS` to use other locations. On macOS, `caffeinate -i` keeps the
machine awake during long runs.

```bash
# Laptop: latency samples, 30 requests per cell (18, 36, 72, and 108 tools by default)
caffeinate -i ./scripts/run_all.sh latency
# Laptop: latency with harness search
CELLS="deferred_forced" caffeinate -i ./scripts/run_all.sh latency
# GPU: all 274 requests, every catalog and order, plus trap-removed
MACHINE=gpu EXTRA="-ngl 99" CELLS="18 36 72 108 36s1 72s1 36s2 72s2 trap_removed" ./scripts/run_all.sh all
# GPU: deferred tools, harness search, and the follow-up turn
MACHINE=gpu EXTRA="-ngl 99" CELLS="deferred deferred_forced" FOLLOWUP=108 ./scripts/run_all.sh all
```

`deferred_forced` uses LFM3's own deferred format. To run LFM3 with found tools added
to its tool list instead, which is the format MiniCPM5 always gets, start an LFM3
server and run the cell directly:

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/LFM3-1.7B-Q4_K_M.gguf --port 8080 -c 32768 --parallel 1 -ngl 99 &
until curl -sf localhost:8080/health > /dev/null; do sleep 2; done   # wait for it to load
python scripts/run_cell.py --model lfm3 --cell deferred_forced_plain --sample all --machine gpu
```

Use `--sample latency --machine laptop` (and no `-ngl 99`) for the laptop timing.

## Scoring

```bash
python scripts/score.py --machine gpu              # summary with intervals
python scripts/score.py --machine gpu --pairs      # most common substitutions
python scripts/score.py --compare 108 deferred_forced
python scripts/score.py --compare-drop 18 108      # does one model lose more?
python scripts/score.py --agreement laptop gpu
python scripts/score.py --machine gpu --opik       # log experiments to Opik
python scripts/measure_memory.py                   # peak memory, laptop
python scripts/make_figures.py                     # all figures
```

Logging to Opik is optional; everything else runs without it. To use it, either
self-host [Opik](https://github.com/comet-ml/opik), which is open source, or create a
[free Comet account](https://www.comet.com/signup), then run `opik configure` once.
`score.py --opik` creates a dataset of the 274 requests and one experiment per result
file, and skips experiments that already exist.

## Using your own tools

The catalog and argument rules come from the Liquid dataset, loaded in
`src/toolscale/data.py`. To test a different set of tools, you need tool definitions
in the same JSON schema format, a comparison kind for each argument (see the dataset's
`scoring.json` for the kinds and how each is matched), and requests with gold calls.
Running cells and scoring work on any catalog in that format. `build_experiment.py`,
the lookalike groups, and the figures are specific to this one, so you'd replace them
with your own core tools, catalog sizes, and plots.

## License and credits

Code in this repo is under the Apache License 2.0 (see `LICENSE`). Third-party
material and its licenses are listed in `NOTICE`: the evaluation data comes from
Liquid AI's phone-assistant-tools dataset (Apache 2.0), and the system prompt and
argument comparison rules follow Liquid's
[GRPO with TRL notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb),
which trains LFM3 on the same dataset. Model weights are not included and are subject
to their own licenses.

Background reading: the [LFM2 technical report](https://arxiv.org/abs/2511.23404) and
the [LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B).
