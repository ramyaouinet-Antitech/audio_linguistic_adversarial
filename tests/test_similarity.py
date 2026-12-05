"""--similarity use|sbert: which sentence-similarity constraint each recipe gets."""
import numpy as np
import pytest

pytest.importorskip("textattack")

import attack  # noqa: E402
from textattack.attack_recipes import PWWSRen2019, TextFoolerJin2019  # noqa: E402
from textattack.constraints.semantics.sentence_encoders.sentence_bert import SBERT  # noqa: E402
from textattack.constraints.semantics.sentence_encoders.universal_sentence_encoder import (  # noqa: E402
    UniversalSentenceEncoder)
from textattack.models.wrappers import ModelWrapper  # noqa: E402


class _Dummy(ModelWrapper):
    model = None

    def __call__(self, texts):
        return np.tile([0.9, 0.1], (len(texts), 1))


def _encoders(atk):
    return [c for c in atk.constraints if isinstance(c, (UniversalSentenceEncoder, SBERT))]


@pytest.fixture(scope="module")
def recipes():
    return {"pwws": PWWSRen2019, "text_fooler": TextFoolerJin2019}


def test_sbert_replaces_use(recipes):
    atk = recipes["text_fooler"].build(_Dummy())
    c, info = attack.configure_similarity(atk, "sbert")
    (only,) = _encoders(atk)
    assert only is c and isinstance(c, SBERT)
    assert info["threshold"] == pytest.approx(0.84) and info["window_size"] == 15


def test_use_keeps_recipe_default(recipes):
    atk = recipes["text_fooler"].build(_Dummy())
    original = next(c for c in atk.constraints if isinstance(c, UniversalSentenceEncoder))
    c, info = attack.configure_similarity(atk, "use")
    assert c is original and info["threshold"] == pytest.approx(0.840845057)
    assert info["threshold_source"] == "recipe default"


def test_use_added_to_pwws(recipes):
    atk = recipes["pwws"].build(_Dummy())
    assert not _encoders(atk)
    c, info = attack.configure_similarity(atk, "use")
    assert isinstance(c, UniversalSentenceEncoder) and info["threshold"] == pytest.approx(0.84)
    assert info["threshold_source"] == "added (recipe has none)"


def test_threshold_override(recipes):
    atk = recipes["text_fooler"].build(_Dummy())
    _, info = attack.configure_similarity(atk, "use", threshold=0.9)
    assert info["threshold"] == pytest.approx(0.9) and info["threshold_source"] == "custom"


def test_average_cosine_similarity():
    from textattack.attack_results import FailedAttackResult, SuccessfulAttackResult

    class _Enc:
        def encode(self, texts):
            return np.array([[1.0, 0.0] if t == "a" else [1.0, 1.0] for t in texts])

    class _R:
        def __init__(self, o, p):
            self.o, self.p = o, p

        def original_text(self):
            return self.o

        def perturbed_text(self):
            return self.p

    ok = _R("a", "b")
    ok.__class__ = type("S", (_R, SuccessfulAttackResult), {})
    bad = _R("a", "a")
    bad.__class__ = type("F", (_R, FailedAttackResult), {})
    assert attack.average_cosine_similarity(_Enc(), [ok, bad]) == pytest.approx(70.71, abs=0.01)
    assert attack.average_cosine_similarity(_Enc(), [bad]) is None
