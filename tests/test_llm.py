"""Language-model surrogates on tiny random checkpoints from the Hugging Face Hub."""

import pytest
import torch
from torch import nn

pytest.importorskip("peft")

from laplacekit_bayesopt import LaplaceDiscreteSurrogate  # noqa: E402
from laplacekit_bayesopt.llm import LoRAFinetune, LoRARegressor, TextEncoder  # noqa: E402

TINY = "hf-internal-testing/tiny-random-{}"
MODELS = {
    "T5Model": ("bidirectional", "mean"),
    "BertModel": ("bidirectional", "mean"),
    "EsmModel": ("bidirectional", "mean"),
    "GPT2Model": ("causal", "last"),
    "LlamaForCausalLM": ("causal", "last"),
}
TEXTS = ["CCO", "c1ccccc1N", "CC(=O)Oc1ccccc1C(=O)O", "CCN", "CCCCCl", "O=C=O"]
QUICK = LoRAFinetune(epochs=2, head_epochs=2)


@pytest.mark.parametrize("arch", MODELS)
def test_the_architecture_sets_attention_and_pooling(arch):
    enc = TextEncoder(TINY.format(arch))

    assert (enc.attention, enc.pooling) == MODELS[arch]


@pytest.mark.parametrize("arch", MODELS)
def test_padding_does_not_change_a_vector(arch):
    enc = TextEncoder(TINY.format(arch))
    alone = enc.embed(TEXTS[:1])
    padded = enc.embed([TEXTS[0], TEXTS[2]])[:1]

    torch.testing.assert_close(alone, padded, atol=1e-5, rtol=1e-4)


def test_an_encoder_decoder_keeps_only_its_encoder():
    enc = TextEncoder(TINY.format("T5Model"))

    assert not any("decoder" in n for n, _ in enc.backbone.named_modules())


def test_esm_matches_plain_transformers():
    from transformers import AutoModel

    enc = TextEncoder(TINY.format("EsmModel"))
    ref = AutoModel.from_pretrained(TINY.format("EsmModel")).eval()
    batch = enc.prepare(TEXTS[:3])

    with torch.no_grad():
        h = ref(**batch).last_hidden_state

    w = batch["attention_mask"].unsqueeze(-1).to(h)

    torch.testing.assert_close(enc.embed(TEXTS[:3]), (h * w).sum(1) / w.sum(1))


def test_a_prompt_wraps_each_text():
    enc = TextEncoder(TINY.format("GPT2Model"), prompt="Molecule {} has")
    plain = TextEncoder(TINY.format("GPT2Model"))

    assert torch.equal(
        enc.prepare(["CCO"])["input_ids"], plain.prepare(["Molecule CCO has"])["input_ids"]
    )

    with pytest.raises(ValueError, match=r"needs a \{\}"):
        TextEncoder(TINY.format("GPT2Model"), prompt="no slot")


@pytest.mark.parametrize(
    ("arch", "targets"),
    [("T5Model", {"q", "v"}), ("EsmModel", {"query", "value"}), ("GPT2Model", {"c_attn"})],
)
def test_adapters_go_on_the_attention(arch, targets):
    net = LoRARegressor(TINY.format(arch))

    assert set(net.encoder.backbone.peft_config["default"].target_modules) == targets


def test_the_head_follows_the_backbone_dtype():
    # conftest makes float64 torch's default; the checkpoints are float32.
    net = LoRARegressor(TINY.format("BertModel"))

    assert {p.dtype for p in net.parameters()} == {torch.float32}


@pytest.mark.parametrize("arch", ["BertModel", "EsmModel", "GPT2Model"])
def test_a_lora_surrogate_fits_and_predicts(arch):
    torch.manual_seed(0)
    net = LoRARegressor(TINY.format(arch))
    net.default_trainer = QUICK
    model = LaplaceDiscreteSurrogate(net, TEXTS[:4], [1.0, 2.0, 1.5, 3.0])
    pred = model.predict(TEXTS[4:])

    assert pred.mean.shape == pred.std.shape == (2,)
    assert torch.isfinite(pred.mean).all() and (pred.std > 0).all()
    assert torch.equal(model.predict(TEXTS[4:]).std, pred.std)
    assert model.sample(TEXTS[4:], 3).shape == (3, 2)


def test_embeddings_make_fixed_features():
    torch.manual_seed(0)
    X = TextEncoder(TINY.format("BertModel")).embed(TEXTS)
    net = nn.Sequential(nn.Linear(X.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
    model = LaplaceDiscreteSurrogate(net, X[:4], [1.0, 2.0, 1.5, 3.0])

    assert model.predict(X[4:]).mean.shape == (2,)


def test_prepare_puts_the_tokens_on_the_models_device():
    encoder = TextEncoder(TINY.format("BertModel")).to("meta")
    tokens = encoder.prepare(TEXTS[:2])

    assert all(t.device.type == "meta" for t in tokens.values())
    assert tokens["input_ids"].dtype == torch.long


@pytest.mark.parametrize(
    ("missing", "makers"),
    [
        ("transformers", ("TextEncoder", "LoRARegressor")),
        ("laplacekit_transformers", ("TextEncoder", "LoRARegressor")),
        ("peft", ("LoRARegressor",)),
    ],
)
def test_a_missing_extra_says_how_to_install_it(monkeypatch, missing, makers):
    import sys

    from laplacekit_bayesopt import llm

    monkeypatch.setitem(sys.modules, missing, None)  # makes `import missing` fail

    for name in makers:
        with pytest.raises(ImportError, match=r"laplacekit-bayesopt\[llm\]"):
            getattr(llm, name)(TINY.format("BertModel"))


def test_the_encoder_embeds_without_peft(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "peft", None)

    assert TextEncoder(TINY.format("BertModel")).embed(TEXTS[:2]).shape[0] == 2


def test_finetuning_needs_laplacekit_transformers(monkeypatch):
    import sys

    from laplacekit_bayesopt.llm import LoRAFinetune

    monkeypatch.setitem(sys.modules, "laplacekit_transformers", None)

    with pytest.raises(ImportError, match=r"laplacekit-bayesopt\[llm\]"):
        LoRAFinetune()(torch.nn.Linear(1, 1), {}, torch.zeros(2, 1), train_Yvar=None)


@pytest.mark.parametrize(
    "error",
    [
        ImportError("cannot import name 'X' from 'transformers'"),
        ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency"),
    ],
)
def test_a_broken_install_keeps_its_own_error(monkeypatch, error):
    import importlib

    from laplacekit_bayesopt import llm

    real = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "transformers":
            raise error
        return real(name, *args, **kwargs)

    monkeypatch.setattr(llm.importlib, "import_module", broken)

    with pytest.raises(ImportError) as info:
        llm.TextEncoder(TINY.format("BertModel"))

    assert info.value is error
