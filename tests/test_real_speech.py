"""Real-speech sets: speaker/gender-balanced selection and set resolution (offline)."""
import json
import os

import pytest

import real_speech


def _utts():
    utts = []
    for s in range(10):
        for k in range(8):
            utts.append({"speaker": f"p{s:03d}", "gender": "F" if s % 2 else "M", "key": k})
    return utts


def test_select_balanced_speakers_and_gender():
    picked = real_speech.select_balanced(_utts(), n_speakers=4, per_speaker=3)
    speakers = {u["speaker"] for u in picked}
    assert len(picked) == 12 and len(speakers) == 4
    genders = [u["gender"] for u in picked if u["key"] == 0]
    assert sorted(genders) == ["F", "F", "M", "M"]
    assert all(u["key"] < 3 for u in picked)  # first utterances per speaker


def test_select_is_deterministic():
    a = real_speech.select_balanced(_utts(), 5, 2, seed=3)
    b = real_speech.select_balanced(_utts(), 5, 2, seed=3)
    assert a == b


def test_resolve_folder_and_manifest(tmp_path, monkeypatch):
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "b.flac").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    assert [os.path.basename(p) for p in real_speech.resolve(str(tmp_path))] == ["a.wav", "b.flac"]

    root = tmp_path / "cache"
    (root / "vctk").mkdir(parents=True)
    (root / "vctk" / "manifest.jsonl").write_text(json.dumps({"file": "p1.wav", "text": "hi"}) + "\n")
    monkeypatch.setattr(real_speech, "cache_root", lambda: root)
    assert real_speech.available() == ["vctk"]
    assert real_speech.resolve("vctk") == [str(root / "vctk" / "p1.wav")]
    with pytest.raises(FileNotFoundError, match="real_speech.py librispeech"):
        real_speech.resolve("librispeech")


def test_write_set_removes_stale_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(real_speech, "cache_root", lambda: tmp_path)
    d = tmp_path / "vctk"
    d.mkdir()
    for name in ("keep.wav", "stale.wav"):
        (d / name).write_bytes(b"x")
    real_speech._write_set("vctk", [{"file": "keep.wav", "text": "t"}])
    assert sorted(p.name for p in d.iterdir()) == ["ATTRIBUTION.txt", "keep.wav", "manifest.jsonl"]
