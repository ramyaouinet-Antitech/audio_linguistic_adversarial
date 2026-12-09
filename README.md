# ling-adv-mcp

An **MCP server for testing your own deepfake speech detector** with transcript-level adversarial attacks.

You expose your detector over HTTP. The server re-words a sentence, speaks it with a neural TTS, sends the audio to your detector, and keeps re-wording until your detector classifies the synthetic speech as *real*. It reports which wordings fooled it. This is a known weakness of audio anti-spoofing models — their verdict can depend on the words spoken, not just the audio ([Nguyen et al., EMNLP 2025](https://arxiv.org/abs/2505.17513)).

An MCP client (Claude Code, Claude Desktop, IDEs) drives it in plain language: *"attack my detector with TextFooler on 20 sentences, cap it at 100 queries each, and show me what got through."*

---

## Install

Needs Python 3.10–3.12. The attack stack (PyTorch + TextAttack + Kokoro TTS) runs on CPU; no GPU required.

**pipx / uv (recommended):**
```bash
uv tool install ling-adv-mcp            # or: pipx install ling-adv-mcp
```
On Linux/Windows without a GPU, install the smaller CPU PyTorch first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Docker:**
```bash
docker build -t ling-adv-mcp .
docker run --rm -i -v ling-adv-data:/data ling-adv-mcp          # stdio for an MCP client
```

**From source:**
```bash
git clone <repo> && cd <repo>
python install.py            # creates .venv, picks the right PyTorch, downloads attack data
```

After any method, download the attack data once if you didn't use `install.py`:
```bash
python -c "import nltk; [nltk.download(r) for r in ['averaged_perceptron_tagger_eng','stopwords','wordnet','omw-1.4','punkt','punkt_tab']]"
```

---

## 1. Connect your detector

Two ways. Pick whichever fits your model. Both are registered as **targets**; clients can only name a registered target — never pass a URL or load code.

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
- `--score-path` locates the score in your JSON response; it supports nesting and list selection, e.g. `status.0.output[class=ai_generated].score`.
- Secrets go in headers as `${VAR}`, read from the environment or a `.env` file — never stored in the target config.

### Option B — Python plugin (local model, no HTTP server)

If your model is a Python object, drop a class into the plugins directory instead of standing up a server. Scaffold one:

```bash
ling-adv-mcp new-plugin mymodel      # writes ~/.cache/ling-adv-mcp/plugins/mymodel.py
```

Fill in `score`:
```python
class Detector:
    threshold = 0.5                       # P(fake) >= threshold => fake
    def __init__(self, **options):        # options come from the target config
        self.model = load_my_model(options.get("checkpoint"))
    def score(self, audio_path: str) -> float:
        return float(self.model.predict(audio_path))   # P(fake) in [0, 1]
    # optional: def score_batch(self, audio_paths): -> list[float]
```

Register it:
```bash
ling-adv-mcp add-target --type plugin --name mymodel --module mymodel \
    --authorization "internal" --option checkpoint=/path/to/model.pt
```

> **Security:** a plugin is arbitrary Python that *you*, the operator, trust. Plugins load only from the plugins directory (never a client-supplied path) and only inside the isolated worker process — never in the MCP server. An MCP client can only name a registered target; it can never add or point at code. Only use plugins you wrote or audited.

The TTS produces 24 kHz mono WAV. For HTTP, resample inside your endpoint; for a plugin, load and resample `audio_path` however your model needs. Targets live in `~/.cache/ling-adv-mcp/targets/`, plugins in `~/.cache/ling-adv-mcp/plugins/`. `--authorization` records who approved the testing; the server refuses targets without it.

## 2. Verify the config

```bash
ling-adv-mcp probe --name mine --text "Hello, this is a test."
```
This prints your detector's raw response and the score the server read from it, so you confirm `--score-path` is right before running an attack.

**The agent can fix the config itself.** If a probe or attack isn't parsing your detector's response, a connected assistant can read and repair the calling convention without you editing JSON:

- `get_target_config` — see how the detector is currently called (request format, `score_path`, headers), with secrets masked.
- `probe_target(overrides=…)` — try a corrected mapping **without saving it** (e.g. a different `score_path`, request format, URL path, or threshold) and see the parsed result. A failed parse still returns the raw response, so the agent can see the real structure and adjust.
- `update_target` — persist the working fix.

What the agent can tune: the request/response mapping, headers, query params, threshold, and the URL **path**. What it **cannot** change: the host, the target type, or any plugin code — those stay fixed by you. A cross-host URL or a type change is rejected.

## 3. Connect an MCP client and attack

```bash
claude mcp add ling-adv -- ling-adv-mcp                     # Claude Code
```
Claude Desktop (`claude_desktop_config.json`):
```json
{"mcpServers": {"ling-adv": {"command": "ling-adv-mcp"}}}
```

Then ask the assistant to run an attack, or call the tools directly.

---

## Tools

| Tool | What it does |
|---|---|
| `server_info` | Registered targets, TTS voices, attacks, device, limits |
| `probe_target` | Send one clip and show the raw response + parsed score; `overrides` tests a corrected mapping without saving |
| `get_target_config` / `update_target` | Read a target's calling convention (secrets masked) and persist a fix — host, type and code stay fixed |
| `score_text` / `score_audio` | Score text (synthesized) or audio files — returns P(real) and label |
| `score_rewrites` | Score your own `{original, rewrite}` pairs — P(real) before/after and whether each flips to "real". The building block of a client-driven attack |
| `start_attack` | Background attack: voices × attacks over transcripts, with a required `query_budget` |
| `get_attack_progress` | Live counts of a running attack; finished cells |
| `get_attack_texts` | The reworded transcripts, with word-level changes and scores |
| `export_attack` | Produce a report **and save the audio**: the original clips, the reworded (adversarial) clips, and a folder of the successful (detector-fooling) ones. Writes `audio/`, `manifest.csv`, `report.md`, and an interactive **`report.html`** (+ `report.css`/`report.js`) with the numbers, audio players per voice, and a conclusive/held badge per clip |
| `get_job_results`, `get_report`, `get_job`, `list_jobs`, `cancel_job` | Read, summarize, follow and stop jobs |

Reports and logs are also resources: `jobs://{id}/report`, `jobs://{id}/log`.

**Attacks:** `pwws`, `text_fooler`, `bae`, `bert_attack` (TextAttack recipes). **Voices:** Kokoro `af_heart`, `am_adam`, `bf_lily`, `bm_george` (American/British, female/male). An attack *succeeds* when a clip your detector flagged as fake (P(real) ≤ 0.5) is classified real (P(real) > 0.5) after re-wording.

---

## How it's built for production

- **Jobs survive disconnects and restarts.** Each attack is a detached process with its state, log and results on disk under `~/.cache/ling-adv-mcp/jobs/`. If your client disconnects or the server restarts, the job keeps running; `list_jobs` finds it again.
- **Model work is isolated.** TTS and attacks run in separate worker processes, so their output can never corrupt the MCP stdio protocol and a crash can't take the server down.
- **The server sets the limits, not the client.** Defaults (change in `~/.cache/ling-adv-mcp/mcp_config.json` or via `LING_ADV_MCP_*` env vars):

  | Limit | Default | Meaning |
  |---|---|---|
  | `max_examples` | 200 | transcripts per attack |
  | `max_query_budget` | 500 | detector calls per transcript |
  | `max_api_calls` | 5000 | worst-case detector calls per job |
  | `max_heavy_jobs` | 1 | attacks at once |
  | `max_jobs` | 3 | all running jobs |

- **Every query is one call to your detector,** so `query_budget` and `num_examples` bound the load you put on it.

HTTP transport (`ling-adv-mcp --transport streamable-http --port 8765`) binds to localhost and has no authentication — don't expose it on a network.

---

## License

MIT (code). The attacks use the Kokoro TTS model (Apache-2.0) and TextAttack (MIT).
