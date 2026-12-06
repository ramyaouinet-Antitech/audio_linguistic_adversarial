"""Live-progress parser and report builder for attack jobs."""
import pytest

from ling_adv_mcp import progress as P

LOG = """\
Using device: mps
[text_fooler] similarity constraint: {'encoder': 'sbert'}
  0%|          | 0/4 [00:00<?, ?it/s]
--------------------------------------------- Result 1 ---------------------------------------------
[[0 (100%)]] --> [[[FAILED]]]
It is the only practical access for vehicles and men.
[Succeeded / Failed / Skipped / Total] 0 / 1 / 0 / 1:  25%|##5       | 1/4
--------------------------------------------- Result 2 ---------------------------------------------
[[1 (96%)]] --> [[[SKIPPED]]]
--------------------------------------------- Result 3 ---------------------------------------------
[[0 (100%)]] --> [[1 (85%)]]

These take the [[shape]] of a long round arch, and its two ends beyond the horizon.

These take the [[mould]] of a long round arch, and its two ends beyond the horizon.
[Succeeded / Failed / Skipped / Total] 1 / 1 / 1 / 3:  75%|#######5  | 3/4
"""


def test_parse_live_results():
    res = P.parse_live_results(LOG)
    assert [r["outcome"] for r in res] == ["failed", "skipped", "success"]
    assert res[0]["p_real_before"] == 0.0            # [[0 (100%)]] -> P(real)=0
    assert res[1]["p_real_before"] == 0.96           # [[1 (96%)]] skipped, already real
    s = res[2]
    assert s["p_real_before"] == 0.0 and s["p_real_after"] == 0.85
    assert s["original"].startswith("These take the shape") and "mould" in s["perturbed"]
    assert s["changes"] == [{"from": "shape", "to": "mould"}]


def test_current_cell_counts():
    c = P.current_cell_counts(LOG)
    assert c == {"succeeded": 1, "failed": 1, "skipped": 1, "completed": 3, "total_in_cell": 4}
    assert P.current_cell_counts("no bar here") is None


def _write_cell(d, success=True):
    import json
    (d / "results").mkdir(parents=True, exist_ok=True)
    (d / "results" / "pwws_af_heart_rawnet2.json").write_text(json.dumps({
        "detector": "rawnet2", "attacker": "pwws", "tts_voice": "af_heart",
        "log_summary": [["Original accuracy:", "100.0%"], ["Attack success rate:", "50.0%"],
                        ["Number of successful attacks:", 1], ["Number of failed attacks:", 1],
                        ["Number of skipped attacks:", 0], ["Avg num queries:", 66.0]],
        "similarity": {"avg_cos_successful": 91.8},
        "calibration": {"detector_eval": {"auc": 0.98, "eer": 0.05, "bonafide": {"recall": 0.78}}},
        "results": [{"original_text": "the whole process", "perturbed_text": "the entirely process",
                     "original_score": 0.01, "perturbed_score": 0.9},
                    {"original_text": "no change here", "perturbed_text": "no change here",
                     "original_score": 0.02, "perturbed_score": 0.1}]}))


def test_finished_cells_and_examples(tmp_path):
    _write_cell(tmp_path)
    cells = P.finished_cells(tmp_path)
    assert len(cells) == 1 and cells[0]["attack_success_rate"] == "50.0%"
    assert cells[0]["real_speech_auc"] == 0.98 and cells[0]["similarity_of_successes"] == 91.8
    ex = P.cell_examples(tmp_path, only_successful=True)
    assert len(ex) == 1 and ex[0]["success"] and ex[0]["changes"] == [{"from": "whole", "to": "entirely"}]
    assert len(P.cell_examples(tmp_path, only_successful=False)) == 2


def test_attack_report(tmp_path):
    _write_cell(tmp_path)
    job = {"id": "j1", "status": "finished", "spec": {"detector": "RAWNET2", "tts": "KokoroTTS",
                                                      "attacks": ["pwws"], "num_examples": 2}}
    md = P.attack_report(job, P.finished_cells(tmp_path))
    assert "Attack report" in md and "Mean attack success rate: 50.0%" in md and "pwws_af_heart_rawnet2" in md
