"""AASIST2 on transformers: fairseq -> transformers key conversion."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from asv_models.aasist2 import Model, _fairseq_to_hf_key, convert_fairseq_state_dict  # noqa: E402


@pytest.mark.parametrize("fs,hf", [
    ("feature_extractor.conv_layers.0.0.weight", "feature_extractor.conv_layers.0.conv.weight"),
    ("feature_extractor.conv_layers.6.2.1.bias", "feature_extractor.conv_layers.6.layer_norm.bias"),
    ("layer_norm.weight", "feature_projection.layer_norm.weight"),
    ("post_extract_proj.bias", "feature_projection.projection.bias"),
    ("encoder.layer_norm.weight", "encoder.layer_norm.weight"),
    ("encoder.layers.23.self_attn.k_proj.weight", "encoder.layers.23.attention.k_proj.weight"),
    ("encoder.layers.0.self_attn_layer_norm.bias", "encoder.layers.0.layer_norm.bias"),
    ("encoder.layers.5.fc1.weight", "encoder.layers.5.feed_forward.intermediate_dense.weight"),
    ("encoder.layers.5.fc2.bias", "encoder.layers.5.feed_forward.output_dense.bias"),
    ("encoder.layers.5.final_layer_norm.weight", "encoder.layers.5.final_layer_norm.weight"),
])
def test_key_mapping(fs, hf):
    assert _fairseq_to_hf_key(fs) == hf


def test_unknown_key_raises():
    m = Model("cpu", ssl_backend="transformers")
    sd = dict(m.state_dict())
    sd["ssl_model.model.something.new"] = torch.zeros(1)
    with pytest.raises(KeyError):
        convert_fairseq_state_dict(sd, m)


def test_real_checkpoint_loads_strictly():
    from vars import aasist2_path
    if not aasist2_path.exists():
        pytest.skip("AASIST2.pth not downloaded")
    m = Model("cpu", ssl_backend="transformers")
    sd = torch.load(aasist2_path, map_location="cpu", weights_only=True)
    m.load_state_dict(convert_fairseq_state_dict(sd, m), strict=True)
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(1, 64600) * 0.05).shape == (1, 2)
