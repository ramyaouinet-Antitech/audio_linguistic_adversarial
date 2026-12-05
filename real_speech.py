"""Real (bona fide) speech sets for checking detectors on human recordings.

    python real_speech.py vctk                 # 40 speakers x 5 utterances (~0.8 GB download, a few minutes)
    python real_speech.py librispeech          # LibriSpeech test-clean subset (346 MB download)
    python real_speech.py voicewukong --path /path/to/VoiceWukong   # after Zenodo access is granted
    python real_speech.py list

Each set is written to <cache>/bonafide/<name>/ as 16 kHz mono WAV files plus
manifest.jsonl (file, text, speaker, gender, accent, source id) and
ATTRIBUTION.txt. attack.py uses them via --calib-bonafide <name>.

Sources
- vctk: CSTR VCTK Corpus 0.92 (CC BY 4.0, Yamagishi et al., University of
  Edinburgh), read from the Parquet mirror `sanchit-gandhi/vctk` on the
  Hugging Face Hub, which allows fetching a subset. The official download
  (Edinburgh DataShare) is a single 11.7 GB nested zip. VCTK is the source of
  ASVspoof 2019's bona fide speech, i.e. in-domain for the detectors here.
- librispeech: LibriSpeech test-clean (CC BY 4.0, Panayotov et al.), read
  audiobooks; out-of-domain real speech.
- voicewukong: the real clips (label 1) of VoiceWukong (CC BY-NC 4.0), the
  paper's dataset. Its Zenodo record is access-restricted, so it has to be
  downloaded manually first.
"""
import argparse
import io
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

SAMPLE_RATE = 16000
VCTK_REPO = "datasets/sanchit-gandhi/vctk"
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"

ATTRIBUTION = {
    "vctk": "CSTR VCTK Corpus 0.92, Yamagishi, Veaux & MacDonald, University of Edinburgh. "
            "CC BY 4.0, https://doi.org/10.7488/ds/2645 (via the Hugging Face mirror sanchit-gandhi/vctk).",
    "librispeech": "LibriSpeech ASR corpus (test-clean), Panayotov, Chen, Povey & Khudanpur, ICASSP 2015. "
                   "CC BY 4.0, https://www.openslr.org/12",
    "voicewukong": "VoiceWukong benchmark, real (bona fide) clips. CC BY-NC 4.0 (non-commercial), "
                   "https://doi.org/10.5281/zenodo.13731918",
}


def cache_root():
    from vars import CACHED_DIR
    return Path(CACHED_DIR) / "bonafide"


def resolve(spec):
    """Name of a fetched set (e.g. 'vctk') or a folder -> list of audio files."""
    p = Path(spec)
    if not p.is_dir():
        p = cache_root() / spec
        if not p.is_dir():
            raise FileNotFoundError(
                f"No real-speech set '{spec}'. Fetch it with: python real_speech.py {spec}  "
                f"(available: {', '.join(available()) or 'none yet'})")
    manifest = p / "manifest.jsonl"
    if manifest.exists():
        return [str(p / json.loads(line)["file"]) for line in manifest.read_text().splitlines() if line.strip()]
    exts = (".wav", ".flac", ".mp3", ".ogg")
    return sorted(str(f) for f in p.iterdir() if f.suffix.lower() in exts)


def available():
    root = cache_root()
    return sorted(d.name for d in root.iterdir() if (d / "manifest.jsonl").exists()) if root.is_dir() else []


# ------------------------------------------------------------------ helpers
def _to_16k_wav(data, sr, out_path):
    import librosa
    import numpy as np
    import soundfile as sf
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        data = librosa.resample(np.asarray(data, dtype=np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
    sf.write(str(out_path), data, SAMPLE_RATE, subtype="PCM_16")


def _write_set(name, rows):
    out = cache_root() / name
    keep = {r["file"] for r in rows}
    for f in out.glob("*.wav"):  # clips left over from an earlier / interrupted fetch
        if f.name not in keep:
            f.unlink()
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "ATTRIBUTION.txt").write_text(ATTRIBUTION[name] + "\n")
    print(f"[real_speech] {len(rows)} clips -> {out}")
    return out


def select_balanced(utts, n_speakers, per_speaker, seed=0):
    """Pick n_speakers (alternating gender where known) x per_speaker
    utterances. utts: dicts with 'speaker', 'gender', 'key' (sort order)."""
    by_spk = defaultdict(list)
    for u in utts:
        by_spk[u["speaker"]].append(u)
    rng = random.Random(seed)
    groups = defaultdict(list)
    for spk in sorted(by_spk):
        groups[(by_spk[spk][0].get("gender") or "?").upper()[:1]].append(spk)
    for g in groups.values():
        rng.shuffle(g)
    order, pools = [], [groups[g] for g in sorted(groups)]
    while any(pools) and len(order) < n_speakers:
        for pool in pools:
            if pool and len(order) < n_speakers:
                order.append(pool.pop())
    picked = []
    for spk in order:
        picked += sorted(by_spk[spk], key=lambda u: u["key"])[:per_speaker]
    return picked


# --------------------------------------------------------------------- VCTK
def fetch_vctk(n_speakers=40, per_speaker=5, mic="mic1", seed=0):
    """Picks speakers from the Parquet footers alone (per-row-group min/max
    statistics give each group's speaker and gender, one small read per
    shard), then downloads one row group (~20 MB) per selected speaker."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"{VCTK_REPO}/data/*.parquet"))
    speakers = {}  # speaker -> {"gender", "shard", "group"} of its first single-speaker row group
    for si, shard in enumerate(shards):
        print(f"[real_speech] reading VCTK index {si + 1}/{len(shards)}", end="\r", flush=True)
        with fs.open(shard, block_size=1 << 16) as fh:
            md = pq.ParquetFile(fh).metadata
        leaf = {md.schema.column(i).path: i for i in range(md.num_columns)}
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            spk, gen = rg.column(leaf["speaker_id"]).statistics, rg.column(leaf["gender"]).statistics
            if spk is None or not spk.has_min_max or spk.min != spk.max:
                continue  # group spans two speakers (or no stats): skip
            speakers.setdefault(spk.min, {"speaker": spk.min, "key": spk.min, "shard": shard, "group": g,
                                          "gender": gen.min if gen is not None and gen.has_min_max else None})
    print()
    chosen = select_balanced(list(speakers.values()), n_speakers, per_speaker=1, seed=seed)

    out = cache_root() / "vctk"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["speaker_id", "audio", "file", "text", "gender", "accent"]
    rows = []
    for i, sp in enumerate(chosen):
        print(f"[real_speech] downloading VCTK speaker {i + 1}/{len(chosen)} ({sp['speaker']})", end="\r", flush=True)
        with fs.open(sp["shard"], block_size=1 << 23) as fh:
            table = pq.ParquetFile(fh).read_row_group(sp["group"], columns=cols).to_pylist()
        utts = sorted((r for r in table if r["file"].endswith(f"_{mic}.flac") and r["text"]),
                      key=lambda r: r["file"])[:per_speaker]
        for r in utts:
            data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            name = Path(r["file"]).stem + ".wav"
            _to_16k_wav(data, sr, out / name)
            rows.append({"file": name, "text": r["text"], "speaker": r["speaker_id"], "gender": r["gender"],
                         "accent": r["accent"], "source_id": Path(r["file"]).name})
    print()
    return _write_set("vctk", rows)


# --------------------------------------------------------------- LibriSpeech
def fetch_librispeech(n_speakers=20, per_speaker=10, seed=0):
    """Streams test-clean.tar.gz once; keeps a balanced subset."""
    import tarfile
    import urllib.request
    import soundfile as sf

    out = cache_root() / "librispeech"
    out.mkdir(parents=True, exist_ok=True)
    texts, audio = {}, {}
    print(f"[real_speech] streaming {LIBRISPEECH_URL} (346 MB)")
    with urllib.request.urlopen(LIBRISPEECH_URL, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name.rsplit("/", 1)[-1]
            if name.endswith(".trans.txt"):
                for line in tar.extractfile(m).read().decode().splitlines():
                    uid, _, text = line.partition(" ")
                    texts[uid] = text.capitalize()
            elif name.endswith(".flac"):
                # Keep at most per_speaker * 3 candidates per speaker in memory.
                spk = name.split("-")[0]
                if sum(1 for k in audio if k.startswith(spk + "-")) < per_speaker * 3:
                    audio[name[:-5]] = tar.extractfile(m).read()
    utts = [{"speaker": uid.split("-")[0], "gender": None, "key": uid, "uid": uid}
            for uid in audio if uid in texts]
    rows = []
    for u in select_balanced(utts, n_speakers, per_speaker, seed):
        data, sr = sf.read(io.BytesIO(audio[u["uid"]]), dtype="float32")
        name = u["uid"] + ".wav"
        _to_16k_wav(data, sr, out / name)
        rows.append({"file": name, "text": texts[u["uid"]], "speaker": u["speaker"], "gender": None,
                     "accent": None, "source_id": u["uid"] + ".flac"})
    return _write_set("librispeech", rows)


# --------------------------------------------------------------- VoiceWukong
def fetch_voicewukong(path, n=200, seed=0):
    """Real clips (label 1) from a manually downloaded VoiceWukong copy."""
    import soundfile as sf
    from utils import load_dataset
    meta = [d for d in load_dataset() if d["label"] == 1]
    rng = random.Random(seed)
    rng.shuffle(meta)
    out = cache_root() / "voicewukong"
    out.mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for d in meta:
        src = Path(path) / d["audio_file"]
        if not src.exists():
            missing += 1
            continue
        data, sr = sf.read(str(src), dtype="float32")
        name = re.sub(r"[^\w.-]", "_", d["audio_file"])
        _to_16k_wav(data, sr, out / name)
        rows.append({"file": name, "text": d["text"], "speaker": None, "gender": d.get("Gender"),
                     "accent": d.get("Accent"), "source_id": d["audio_file"]})
        if len(rows) >= n:
            break
    if not rows:
        raise FileNotFoundError(f"No VoiceWukong real clips found under {path} (expected e.g. "
                                f"{path}/Alldataset32K/en/audio3.wav)")
    return _write_set("voicewukong", rows)


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["vctk", "librispeech", "voicewukong", "list"])
    ap.add_argument("--speakers", type=int, default=None, help="Number of speakers (vctk 40, librispeech 20)")
    ap.add_argument("--per-speaker", type=int, default=None, help="Utterances per speaker (vctk 5, librispeech 10)")
    ap.add_argument("--mic", default="mic1", choices=["mic1", "mic2"], help="VCTK microphone")
    ap.add_argument("--path", default=None, help="voicewukong: folder of the downloaded dataset")
    ap.add_argument("--n", type=int, default=200, help="voicewukong: number of real clips")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.source == "list":
        for name in available():
            print(f"{name:12} {len(resolve(name)):5} clips  {cache_root() / name}")
        return
    if args.source == "vctk":
        fetch_vctk(args.speakers or 40, args.per_speaker or 5, args.mic, args.seed)
    elif args.source == "librispeech":
        fetch_librispeech(args.speakers or 20, args.per_speaker or 10, args.seed)
    else:
        if not args.path:
            ap.error("voicewukong needs --path (the Zenodo record is access-restricted: request access at "
                     "https://zenodo.org/records/13731918, download it, then point --path at it)")
        fetch_voicewukong(args.path, args.n, args.seed)


if __name__ == "__main__":
    main()
