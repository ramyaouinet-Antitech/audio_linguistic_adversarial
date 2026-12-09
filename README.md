# ling-adv-mcp

An **MCP server for testing your own deepfake speech detector** with transcript-level adversarial attacks.

You connect your detector. The server takes a sentence, re-words it, speaks it with a neural text-to-speech voice, sends the audio to your detector, and keeps re-wording until your detector classifies the synthetic speech as **real**. It then reports which wordings fooled it. This is a known weakness of audio anti-spoofing models: their verdict can depend on the exact words spoken, not just the audio ([Nguyen et al., EMNLP 2025](https://arxiv.org/abs/2505.17513)).

An MCP client (Claude Code, Claude Desktop, an IDE) drives it in plain language — *"attack my detector with TextFooler on 20 sentences, cap it at 100 queries each, then show me what got through and save the audio."*

---

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Connect your detector](#connect-your-detector)
- [Use it from an MCP client](#use-it-from-an-mcp-client)
- [Tools](#tools)
- [Reports and audio](#reports-and-audio)
- [When the config needs fixing](#when-the-config-needs-fixing)
- [Limits and safety](#limits-and-safety)
- [Configuration](#configuration)
- [Command-line reference](#command-line-reference)

---

## Install

Python **3.10–3.12**. The attack stack (PyTorch + TextAttack + the Kokoro TTS) runs on **CPU** — no GPU required.

### pipx / uv (recommended)

```bash
uv tool install ling-adv-mcp         # or: pipx install ling-adv-mcp
```

On **Linux or Windows without a GPU**, install the smaller CPU PyTorch first (otherwise pip pulls the large CUDA build):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then download the data the attacks need, once:

```bash
python -c "import nltk; [nltk.download(r) for r in ['averaged_perceptron_tagger_eng','stopwords','wordnet','omw-1.4','punkt','punkt_tab']]"
```

### Docker

```bash
docker build -t ling-adv-mcp .
docker run --rm -i -v ling-adv-data:/data ling-adv-mcp         # stdio, for an MCP client
```

The image bundles CPU PyTorch and the attack data. Targets and job state persist in the `/data` volume.

### From source

```bash
git clone https://github.com/ramyaouinet-Antitech/audio_linguistic_adversarial.git
cd audio_linguistic_adversarial
python install.py            # creates .venv, picks the right PyTorch, downloads attack data
```

`python install.py --accelerator cuda` installs a CUDA build. Extra TTS engines: `--with-f5` (F5-TTS cloning), `--with-coqui` (XTTS v2 cloning); `--with-use` adds the Universal Sentence Encoder similarity check.

---

## Quick start

```bash
# 1. register your detector (an HTTP endpoint that scores audio)
ling-adv-mcp add-target --name mine \
    --url http://localhost:8000/detect \
    --score-path result.fake_probability --score-meaning fake \
    --authorization "internal red-team, ticket SEC-123"

# 2. verify the config reads your detector's response correctly
ling-adv-mcp probe --name mine --text "Hello, this is a test."

# 3. connect it to an MCP client
claude mcp add ling-adv -- ling-adv-mcp         # Claude Code

# 4. ask the assistant:  "attack target 'mine' with text_fooler on 20 sentences,
#    query budget 100, then export the report and audio."
```

---

## Connect your detector

Your detector becomes a **target**. There are two kinds. A client can only *name* a registered target — it can never pass a URL or load code.

### Option A — HTTP endpoint (any language)

Your endpoint takes an audio file and returns a JSON score:

```python
from fastapi import FastAPI, UploadFile
app = FastAPI()

@app.post("/detect")
async def detect(file: UploadFile):
    audio = await file.read()
    return {"fake_probability": float(my_model.predict(audio))}
```

Register it:

```bash
ling-adv-mcp add-target --name mine \
    --url http://localhost:8000/detect \
    --score-path result.fake_probability --score-meaning fake \
    --authorization "internal red-team, ticket SEC-123" \
    --header "Authorization: Bearer ${MY_KEY}"
```

- `--score-path` locates the score in your JSON response. It supports nesting and list selection, e.g. `status.0.output[class=ai_generated].score`.
- `--score-meaning fake` if the score is P(fake); `real` if it is P(real).
- `--request-format` is `multipart` (a file upload, the default), `json_base64`, or `raw` bytes.
- Secrets go in headers as `${VAR}` and are read from the environment or a `.env` file — never stored in the target file.

### Option B — Python plugin (local model, no HTTP server)

If your model is a Python object, drop a class into the plugins directory instead of standing up a server:

```bash
ling-adv-mcp new-plugin mymodel          # writes ~/.cache/ling-adv-mcp/plugins/mymodel.py
```

Fill in `score`:

```python
class Detector:
    threshold = 0.5                       # P(fake) >= threshold => fake
    def __init__(self, **options):        # options come from the target config
        self.model = load_my_model(options.get("checkpoint"))
    def score(self, audio_path: str) -> float:
        return float(self.model.predict(audio_path))   # P(fake) in [0, 1]
    # optional, for speed: def score_batch(self, audio_paths): -> list[float]
```

Register it:

```bash
ling-adv-mcp add-target --type plugin --name mymodel --module mymodel \
    --authorization "internal" --option checkpoint=/path/to/model.pt
```

> **Security:** a plugin is arbitrary Python that *you*, the operator, trust. Plugins load only from the plugins directory (never a client-supplied path) and only inside the isolated worker process — never in the MCP server itself. Only use plugins you wrote or audited.

The TTS produces **24 kHz mono WAV**. For an HTTP endpoint, resample inside it; for a plugin, load and resample `audio_path` however your model needs.

### Verify

Always probe before attacking — it shows your detector's raw response and the score the server read from it, so you catch a wrong `--score-path` early:

```bash
ling-adv-mcp probe --name mine --text "Hello, this is a test."
```

---

## Use it from an MCP client

**Claude Code:**

```bash
claude mcp add ling-adv -- ling-adv-mcp
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{"mcpServers": {"ling-adv": {"command": "ling-adv-mcp"}}}
```

Pass secrets through the client's env, e.g. `claude mcp add ling-adv --env MY_KEY=... -- ling-adv-mcp`, or put them in a `.env` file.

Then talk to the assistant, or call the tools directly. A typical session:

1. `server_info` — see your targets, the voices, attacks and limits.
2. `probe_target` — confirm the detector is read correctly.
3. `start_attack` — launch an attack (returns a job id; it runs in the background).
4. `get_attack_progress` — watch live counts.
5. `get_attack_texts` / `get_job_results` — read the reworded sentences that got through.
6. `export_attack` — write the report and save the audio.

**Attacks:** `pwws`, `text_fooler`, `bae`, `bert_attack` (TextAttack recipes). An attack **succeeds** when a clip your detector flagged as fake (P(real) ≤ 0.5) is classified real (P(real) > 0.5) after re-wording.

### Voices and TTS engines

The `tts` and `voices` arguments on `start_attack` / `score_text` select how the speech is generated. Detectors react differently to different TTS, so testing more than one is useful. `server_info` and `ling-adv-mcp list-voices` show what's available.

| TTS | Voices | Install / requirement |
|---|---|---|
| **KokoroTTS** (default) | `af_heart`, `am_adam`, `bf_lily`, `bm_george` (US/UK, F/M) | built in, CPU |
| **OpenAITTS** | `alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`, `coral` | set `OPENAI_KEY` |
| **F5TTS** | your reference clips (zero-shot cloning) | `--with-f5`; each voice needs a transcript |
| **CoquiTTS** | your reference clips (XTTS v2 cloning) | `--with-coqui`, `COQUI_TOS_AGREED=1` (non-commercial licence) |

For the **cloning** engines you supply the voices — drop a reference clip into the voices directory:

```bash
ling-adv-mcp add-voice --name alice --audio /path/to/alice.wav \
    --transcript "the exact words spoken in the clip"     # transcript required for F5TTS
```

Then attack with `tts: "F5TTS"` (or `"CoquiTTS"`) and `voices: ["alice"]`. Reference clips live in `~/.cache/ling-adv-mcp/voices/`; `ling-adv-mcp list-voices` lists them.

---

## Tools

| Tool | What it does |
|---|---|
| `server_info` | Registered targets, voices, attacks, device, limits |
| `probe_target` | Send one clip and show the raw response + parsed score; `overrides` tests a corrected mapping without saving |
| `get_target_config` / `update_target` | Read a target's calling convention (secrets masked) and persist a fix — host, type and code stay fixed |
| `score_text` / `score_audio` | Score text (synthesized) or audio files — returns P(real) and label |
| `score_rewrites` | Score your own `{original, rewrite}` pairs — P(real) before/after and whether each flips to real. The building block of a client-driven attack |
| `start_attack` | Background attack: voices × attacks over transcripts, with a required `query_budget` |
| `get_attack_progress` | Live counts of a running attack; finished cells |
| `get_attack_texts` | The reworded transcripts, with word-level changes and scores |
| `export_attack` | Produce a report **and save the audio** (see below) |
| `get_job_results`, `get_report`, `get_job`, `list_jobs`, `cancel_job` | Read, summarize, follow and stop jobs |

Reports and logs are also MCP resources: `jobs://{id}/report`, `jobs://{id}/log`.

---

## Reports and audio

`export_attack` collects everything from a finished attack into an export folder:

```
report.html  report.css  report.js      # interactive, browsable report
report.md    manifest.csv                # markdown summary + spreadsheet
audio/originals/        audio/adversarial/        audio/successful/
```

- **`audio/originals/`** — the original sentence spoken by each voice.
- **`audio/adversarial/`** — the reworded (modified) version.
- **`audio/successful/`** — the clips that **fooled** your detector (classified real); the filename includes the P(real), e.g. `text_fooler_af_heart_007_REAL_0.78.wav`.
- **`report.html`** — open it in a browser: KPI tiles (attacked / conclusive / success rate / held), success-rate bars by voice and attack, and one card per clip with the P(real) before → after, the changed words highlighted, audio players for the original and adversarial voices, and a **conclusive/held** badge. Filter by outcome, voice or attack; search; light/dark.
- **`manifest.csv`** — every clip as a row (voice, attack, scores, success, change, texts, audio paths).

Pass `out_dir` to put the export somewhere you can browse, or `only_successful: true` to keep just the clips that got through.

---

## When the config needs fixing

If a probe or attack isn't parsing your detector's response, a connected assistant can repair the calling convention itself — no JSON editing:

- `get_target_config` — see how the detector is currently called, secrets masked.
- `probe_target(overrides=…)` — try a corrected mapping (e.g. a different `score_path`, request format, URL path, or threshold) **without saving**; a failed parse still returns the raw response, so the agent can see the real shape and adjust.
- `update_target` — persist the working fix.

Tunable: the request/response mapping, headers, query params, threshold, and the URL **path**. **Not** tunable (the security boundary): the host, the target type, or any plugin code — a cross-host URL, a type change, or a code reference is rejected.

---

## Limits and safety

- **Jobs survive disconnects and restarts.** Each attack is a detached process with its state, log and results on disk under `~/.cache/ling-adv-mcp/jobs/`. If the client disconnects or the server restarts, the job keeps running; `list_jobs` finds it.
- **Model work is isolated** in worker processes, so it can't corrupt the MCP stdio protocol and a crash can't take the server down.
- **The server sets the limits, not the client:**

  | Limit | Default | Meaning |
  |---|---|---|
  | `max_examples` | 200 | transcripts per attack |
  | `max_query_budget` | 500 | detector calls per transcript |
  | `max_api_calls` | 5000 | worst-case detector calls per job |
  | `max_heavy_jobs` | 1 | attacks at once |
  | `max_jobs` | 3 | all running jobs |

- **Every query is one call to your detector,** so `query_budget` and `num_examples` bound the load you put on it. Attacks on a target require a `query_budget`.
- **Targets must carry an `authorization` field** (who approved the testing); the server refuses targets without it, and clients can only name a registered target.
- The HTTP transport (`ling-adv-mcp --transport streamable-http`) binds to localhost and has **no authentication** — don't expose it on a network.

---

## Configuration

Settings live in `~/.cache/ling-adv-mcp/mcp_config.json` (override any with a `LING_ADV_MCP_<NAME>` environment variable):

| Setting | Default |
|---|---|
| `jobs_dir` | `~/.cache/ling-adv-mcp/jobs` |
| `targets_dir` | `~/.cache/ling-adv-mcp/targets` |
| `plugins_dir` | `~/.cache/ling-adv-mcp/plugins` |
| `max_examples`, `max_query_budget`, `max_api_calls`, `max_heavy_jobs`, `max_jobs`, `max_texts_per_score` | see the table above |

Other environment variables: `LING_ADV_CACHE_DIR` (move the whole cache), `LING_ADV_DEVICE=cpu|cuda|mps` (force the TTS device).

---

## Command-line reference

```bash
ling-adv-mcp                       # run the MCP server over stdio (what clients launch)
ling-adv-mcp --transport streamable-http --port 8765   # run over local HTTP

ling-adv-mcp add-target --name N --url URL --score-path PATH --authorization WHO [--header "H: v"] [...]
ling-adv-mcp add-target --type plugin --name N --module M --authorization WHO [--option k=v]
ling-adv-mcp new-plugin NAME       # scaffold a plugin file in the plugins directory
ling-adv-mcp list-targets
ling-adv-mcp probe --name N --text "..."   # or --audio file.wav
```

---

## License

MIT (code) — © 2026 Ramy Aouinet, Antitech Inc.; derived from the MIT-licensed research code of Nguyen et al. The default attack stack uses the Kokoro TTS model (Apache-2.0) and TextAttack (MIT).

The optional TTS backends carry their own terms: **CoquiTTS** uses the XTTS v2 model under the [Coqui Public Model License](https://coqui.ai/cpml) (**non-commercial** — gated behind `COQUI_TOS_AGREED=1`), and **OpenAITTS** calls OpenAI's **paid** API under OpenAI's terms. Neither is installed by default.
