# What You Read Isn’t What You Hear: Linguistic Sensitivity in Deepfake Speech Detection

[![arXiv](https://img.shields.io/badge/arXiv-2505.17513-b31b1b.svg)](https://arxiv.org/abs/2505.17513)

The official codebase of "What You Read Isn’t What You Hear" - EMNLP 2025 publication.

## Table of Contents

- [Introduction](#introduction)
- [Setup Instructions](#setup-instructions)
- [Usage](#usage)
- [Website](#website)
- [Citation](#citation)

# Audio Linguistic Adversarial Research

This repository contains code and resources for researching adversarial attacks in audio linguistics, specifically focusing on the linguistic sensitivity of deepfake speech detection.

## Introduction

This repository contains the code and resources for our paper, "What You Read Isn't What You Hear: Linguistic Sensitivity in Deepfake Speech Detection." It provides the framework for transcript-level adversarial attacks against audio anti-spoofing systems and the tools for comprehensive feature analysis.

## Setup Instructions

Works on macOS, Windows and Linux. The installer detects your OS, CPU architecture and GPU, then creates a `.venv` with the right PyTorch build:

| Platform | PyTorch build | Device used at runtime |
|---|---|---|
| macOS, Apple Silicon | PyPI (includes MPS) | `mps` |
| macOS, Intel | PyPI, CPU (PyTorch 2.2 at most; limited) | `cpu` |
| Linux / Windows + NVIDIA GPU | CUDA build matching your driver | `cuda` |
| Linux + AMD GPU | ROCm build | `cuda` (ROCm) |
| Linux / Windows, no GPU | CPU-only build (much smaller download) | `cpu` |

The installer only needs a Python of 3.8 or later. If Python 3.10 to 3.12 is not installed, it downloads 3.11 through [uv](https://docs.astral.sh/uv/), and installs uv into a private folder if it is missing. No compilers or system packages are needed for the default setup.

```bash
# macOS / Linux
./setup.sh                      # or: python3 install.py

# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File setup.ps1     # or: py install.py
```

Choose what to install with `--extras` (default `attack,kokoro`):

| Group | What it adds |
|---|---|
| *(core, always)* | API detector + `probe_api.py` (`--extras none` installs only this) |
| `attack` | TextAttack pipeline, RawNet2 and CLAD detectors |
| `kokoro` | Kokoro TTS (default TTS) |
| `f5` | F5-TTS (voice `f5tts_male`; `BradPitt` is used for the paper's case study) |
| `coqui` | XTTS v2 voice cloning: DonaldTrump, ElonMusk, TaylorSwift, OprahWinfrey. Model licence is non-commercial ([CPML](https://coqui.ai/cpml)). Set `COQUI_TOS_AGREED=1` in `.env` once you accept it. Slow without an NVIDIA GPU |
| `use` | TensorFlow + TF-Hub for the paper's Universal Sentence Encoder similarity check (`--similarity use`) |
| `dev` | pytest |

FFmpeg is not required: when torchaudio can't find it, the reference clips for F5 and Coqui are read with soundfile instead.

Other options: `--all`, `--accelerator cpu|cuda|rocm|mps`, `--python 3.12`, `--download-models`, `--no-uv`, `--recreate`, `--dry-run`. Run `python install.py --help` for the full list.

All detectors (AASIST2, RawNet2, CLAD and API) work on every platform. AASIST2's XLS-R front end runs on Hugging Face `transformers`, loading the same fine-tuned weights as the original `fairseq` implementation. `scripts/aasist2_parity.py` checks the two against each other. To use the original backend (Linux, Python 3.10), run `python install.py --with-aasist2` and set `LING_ADV_AASIST2_BACKEND=fairseq`.

Runtime environment variables: `LING_ADV_DEVICE=cpu|cuda|mps` forces a device, and `LING_ADV_CACHE_DIR` moves the model and audio cache (default `~/.cache/audio_linguistic_adversarial`).

## Usage

To activate your environment and run an attack:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python attack.py -d RAWNET2 -t KokoroTTS --num-examples 5
```

#### Detector audio input

The local detectors (AASIST2, RawNet2, CLAD) were trained on 16 kHz audio cut to 64,600 samples (about 4 s). By default each TTS clip is resampled to 16 kHz and scored **over the whole clip** in non-overlapping ~4 s windows. The final window is aligned to the end of the clip, and the clip's score is the mean P(real) across its windows.

| Flag | Effect |
|---|---|
| `--window-agg min` | Score a clip by its most suspicious window instead of the mean |
| `--window-mode first` | Score only the first window |
| `--legacy-audio` | Reproduce the paper's original pipeline: no resampling (the detector sees the TTS's native rate) and only the first window. Results get a `_legacy` suffix |

The settings used are recorded under `audio_pipeline` in each results file.

#### Batch-norm calibration

Before attacking, each local detector's batch-norm statistics are adapted to the TTS voice, as in the paper (App. B.1). Calibration uses transcripts shorter than 10 words, which are never attacked. It keeps going until detection accuracy on a held-out set of those sentences reaches 90%. The first round uses each detector's original calibration size; later rounds add more sentences.

| Flag | Effect |
|---|---|
| `--calib-target 0.9` | Target held-out detection accuracy. `0` restores the original fixed-size calibration |
| `--calib-step 40`, `--calib-max 400` | Sentences added per extra round, and the overall cap |
| `--calib-val 50` | Size of the held-out set used to measure accuracy |
| `--calib-patience 3` | Stop after this many rounds without improvement. Batch-norm statistics are a moving average, so accuracy levels off. The best round's statistics are kept |
| `--calib-bonafide DIR` | Report P(real) on real recordings in `DIR` after calibration. Calibration only sees synthetic audio, so this catches a detector that has learned to call everything fake |

The calibration history is saved under `calibration` in each results file.

#### Sentence-similarity check

Every attack only accepts word swaps that keep the sentence's meaning close to the original:

| Flag | Constraint |
|---|---|
| `--similarity sbert` (default) | SBERT `all-MiniLM-L6-v2`, threshold 0.84 for every attack. No TensorFlow needed |
| `--similarity use` | The paper's setup: Universal Sentence Encoder with each recipe's published threshold (TextFooler 0.841, BAE 0.936, BERT-Attack 0.2, all angular). PWWS has no similarity check in its recipe, so it gets USE at 0.84. Needs the `use` extra. Results get a `_use` suffix |
| `--sim-threshold X` | Override the threshold in either mode |

Each results file records the constraint used under `similarity`, including `avg_cos_successful`. That is the paper's COS metric: the mean cosine similarity (0–100) between original and adversarial sentences of successful attacks.

### MCP server

The `ling_adv_mcp` package exposes the toolkit to any MCP client (Claude Code, Claude Desktop, IDEs and others), so an assistant can run attacks, evaluations and analyses on your machine.

**Install:** `python install.py --extras attack,kokoro,mcp`, plus any other groups you need.

**Register with Claude Code:**

```bash
claude mcp add ling-adv -- /path/to/repo/.venv/bin/ling-adv-mcp            # macOS / Linux
claude mcp add ling-adv -- C:\path\to\repo\.venv\Scripts\ling-adv-mcp.exe  # Windows
```

**Or Claude Desktop** (`claude_desktop_config.json`):

```json
{"mcpServers": {"ling-adv": {"command": "/path/to/repo/.venv/bin/ling-adv-mcp"}}}
```

| Tool | What it does |
|---|---|
| `server_info` | Detectors (local, plus approved API targets), TTS engines and voices with their status, attacks, real-speech sets, device, limits |
| `score_text` / `score_audio` | Synthesize text (or take audio files) and return each detector's P(real) and label. These usually return within a minute |
| `start_attack` | Background attack job: detector × voices × attacks on dataset or custom transcripts |
| `start_detector_evaluation` | Clean evaluation on synthetic vs real speech (accuracy, F1, AUC, EER) |
| `start_analysis` | The paper's Section 6 feature analysis over finished attack jobs |
| `start_paper_replication` | The paper's open-source grid under the original and fixed pipelines, plus a comparison with the paper's tables |
| `score_rewrites` | Score your own reworded transcripts: P(real) before/after and whether each flips the detector to "real". The building block of a client-driven attack |
| `get_attack_progress` | Live state of a running attack: finished cells plus the current cell's running counts |
| `get_attack_texts` | The reworded transcripts an attack produced, with word-level changes and scores |
| `get_report` | The full markdown report for a job (comparison, analysis, evaluation or attack summary); can save it to a file |
| `get_job`, `get_job_results`, `list_jobs`, `cancel_job` | Follow, page through and stop jobs |

Reports and logs are also MCP resources: `jobs://{id}/report` and `jobs://{id}/log`. A connected agent can watch an attack with `get_attack_progress`, pull the reworded sentences with `get_attack_texts`, and run its own attack loop by proposing rewrites to `score_rewrites`.

- **Jobs run in the background:** each one is a detached process with its own folder under `~/.cache/audio_linguistic_adversarial/jobs/`, holding its state, log and results. Jobs keep running if the client disconnects or the server restarts. On macOS the machine is kept awake while a job runs (plugged in).
- **Model work never runs inside the server process,** so library output can't corrupt the stdio protocol.
- **Limits are set by the server, not the client.** Defaults: 200 transcripts per job, 500 queries per transcript, one heavy job at a time, and 5,000 worst-case calls per job for API targets. Change them in `~/.cache/audio_linguistic_adversarial/mcp_config.json` or with `LING_ADV_MCP_<SETTING>` environment variables.
- **API targets** come only from [`configs/targets/`](configs/targets/README.md), and each needs an `authorization` field. Clients can't pass URLs, and attacks on API targets require a query budget.
- **HTTP:** `ling-adv-mcp --transport streamable-http --port 8765` serves on 127.0.0.1. There's no authentication, so don't expose it on a network.

### Real-speech evaluation

Calibration only uses synthetic speech, so a detector can end up calling everything fake. To check detectors on human recordings, fetch a real-speech set:

```bash
python real_speech.py vctk          # VCTK 0.92 (CC BY 4.0): 40 speakers x 5 utterances, ~0.8 GB download
python real_speech.py librispeech   # LibriSpeech test-clean (CC BY 4.0): 20 x 10, 346 MB download
python real_speech.py voicewukong --path DIR   # the paper's dataset (access-restricted on Zenodo; manual download)
python real_speech.py list
```

- **VCTK:** this is where ASVspoof's real speech comes from, so it matches the detectors' training data. It's read from a Parquet mirror on Hugging Face so that only the selected recordings are downloaded; the official Edinburgh zip is a single 11.7 GB file. LibriSpeech is out-of-domain real speech. Sets are stored as 16 kHz WAV, with a manifest and an attribution file, under `~/.cache/audio_linguistic_adversarial/bonafide/`.
- **During attacks:** `attack.py` scores the set after calibration and records the detector's real-speech accuracy, F1, AUC and EER in every results file. `--calib-bonafide` defaults to `auto`, which uses VCTK if it has been fetched; it also takes a set name, a folder, or `none`. The analysis uses these scores as the Spoof F1 and Bona-fide F1 features.
- **Clean evaluation (no attack):** `python scripts/evaluate_detectors.py --detectors RAWNET2,CLAD,AASIST2 --real vctk,librispeech` reports, per detector, the share of TTS clips caught and real clips accepted, plus AUC and EER.

### Feature analysis (paper Section 6)

Install with `python install.py --extras attack,kokoro,analysis,aesthetics`. Then point the analysis at a folder of attack results:

```bash
python -m analysis.run experiment_results/ --out analysis_out/
```

It writes `features.csv` (one row per attacked transcript), `vif.csv`, `regression.csv` (Table 5), `approximators.csv` (Table 7) and `report.md`.

| Group | Features (all deltas are perturbed − original) |
|---|---|
| Linguistic | perturbed %, Δ Dale-Chall readability, Δ LM perplexity, Δ dependency-tree depth, semantic similarity (reported; left out of the regression, as in the paper) |
| Acoustic | DTW distance between log-mel spectrograms, Δ duration, Δ phoneme perplexity (CharsiuG2P), Δ Audiobox Aesthetics (CE / CU / PC / PQ) |
| Per experiment | Audio Encoder Similarity, the detector's clean Spoof F1 and Bona-fide F1. `attack.py` records these; the F1 scores need `--calib-bonafide DIR` |

- **Observations and target:** each attacked transcript is one observation. The target is whether the detector classifies the adversarial audio as bona fide. Features are z-scored, and features that are constant or redundant (VIF > 1000) are dropped and listed in the report.
- **Approximators:** LogReg, XGBoost, Random Forest, SVM (poly kernel), LightGBM and AdaBoost, scored with stratified 5-fold cross-validation.
- **Choices the paper leaves open** are options, and each one is recorded in the report:
  - `--ppl-model`: default `gpt2`. The paper used Llama 3, which is gated on Hugging Face; for example, pass `meta-llama/Llama-3.2-1B` after accepting its licence.
  - `--g2p-model`
  - `--similarity sbert|use`
  - spaCy `en_core_web_sm` for tree depth
  - mel settings 16 kHz / 25 ms / 10 ms / 80 bands
- **Audio:** clips are taken from the TTS cache, and missing ones are re-synthesized (`--no-synthesize` turns that off). Run `--help` for `--skip` and the other options.
- **macOS:** if Homebrew's `libomp` isn't installed, the command uses PyTorch's bundled copy for XGBoost and LightGBM.

Run the tests with `python -m pytest`. Set `LING_ADV_SMOKE=1` to include the end-to-end Kokoro → RawNet2 test.

### Attacking any detector behind an HTTP API

Use `-d API` to target any deepfake-detection API. You describe how to call it in a small JSON config: the URL, auth headers, how the audio is sent, and where the score is in the response. Copy [configs/api_detector.example.json](configs/api_detector.example.json) as a starting point. Secrets go in `.env` and are referenced as `${VAR}` (see `.env_example`).

| Key | Meaning |
|---|---|
| `url`, `method`, `headers`, `query_params` | Where and how to call the API. `${VAR}` is expanded from the environment. |
| `request.format` | `multipart` (form-file upload in `file_field`), `json_base64` (base64 audio in `audio_field` of a JSON body) or `raw` (audio bytes as the body). `extra_fields` are sent with every request. |
| `response.score_path` | Path to the score in the JSON response. Use dots for keys, integers for list indices, and `[key=value]` to select a list item, e.g. `status.0.response.output.0.classes[class=ai_generated].score`. |
| `response.score_meaning` | `fake` if the score is P(fake/spoof), or `real` if it is P(bona fide). |
| `response.score_max` | Set to `100` if the API returns percentages. |
| `response.label_path`, `fake_labels` | For APIs that return only a label instead of a score. |
| `threshold` | Audio counts as fake when P(fake) >= threshold. |
| `max_retries`, `retry_backoff`, `timeout`, `min_interval_sec`, `concurrency` | Retries on 429 and 5xx responses, plus rate limiting and parallelism. |
| `cache` | Caches responses by audio content and config, so re-runs don't re-query the API. |
| `cost_per_hour` | Optional. Adds a cost estimate to the results. |

First check that the config parses the API's response correctly:

```bash
python probe_api.py --api-config configs/my_api.json --audio voice_profiles/male.wav
python probe_api.py --api-config configs/my_api.json --text "Hello, this is a test." --tts KokoroTTS
```

Then run the attack:

```bash
python attack.py -d API --api-config configs/my_api.json \
    --attacks text_fooler --num-examples 20 --query-budget 100
# --api-url overrides the config URL. Without a config, the defaults expect a
# multipart "file" upload and a top-level "score" field holding P(fake).
```

Results are written to `commercial_results/text_fooler_<voice>_<name>.json`. Each file includes the attack summary, the per-example original and perturbed texts and scores, and `detector_stats` (API calls, cache hits, audio hours, estimated cost).

Other options for all detectors: `--attacks pwws,text_fooler,bae,bert_attack`, `--num-examples N`, `--query-budget N`, `--data my_texts.txt` (one transcript per line), `--voices af_heart,am_adam` and `-s False` (re-run even if results exist). An API detector defaults to TextFooler on [data/commercial_data.txt](data/commercial_data.txt) with one voice. Every query is a paid API call, so set `--num-examples` and `--query-budget` when starting out.

## Website
Please visit our website for more information: https://lethaiq.github.io/linguistic-sensitivity-deepfake-voice/

## Citation

If you use this code or resources in your research, please cite our paper:

```bibtex
@misc{nguyen2025readisnthearlinguistic,
      title={What You Read Isn't What You Hear: Linguistic Sensitivity in Deepfake Speech Detection}, 
      author={Binh Nguyen and Shuji Shi and Ryan Ofman and Thai Le},
      year={2025},
      eprint={2505.17513},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2505.17513}, 
}
```