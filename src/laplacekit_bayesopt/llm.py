r"""Language models as surrogates, following Kristiadi et al. 2024 ("A Sober Look").

`LoRARegressor` is a pretrained language model with LoRA adapters and a small MLP head.
It takes texts, such as SMILES. With `LaplaceDiscreteSurrogate`, it is fine-tuned on the data and
the Laplace approximation covers the adapters and the head:

```python
model = LaplaceDiscreteSurrogate(LoRARegressor(), smiles, y)
pred = model.predict(candidates)
```

`TextEncoder` is the language model alone. Its `embed` turns texts into fixed features,
for a surrogate that is cheaper to train:

```python
features = TextEncoder().embed(smiles)  # [N, d]
model = LaplaceDiscreteSurrogate(mlp, features[seen], y[seen])
```

Both default to T5Chem (`GT4SD/multitask-text-and-chemistry-t5-base-augm`) and take
other models on the Hugging Face Hub by name: an encoder (BERT, ChemBERTa, ESM-2), an
encoder-decoder (T5, BART), of which only the encoder is used, or a decoder (GPT-2,
Llama).

Needs `pip install "laplacekit-bayesopt[llm]"`.
"""

import contextlib
import dataclasses
import importlib
import math
import warnings
from collections.abc import Callable, Generator
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn

import laplacekit as lk
from laplacekit.core import LaplacePosterior

__all__ = ["LoRAFinetune", "LoRARegressor", "TextEncoder"]

T5CHEM = "GT4SD/multitask-text-and-chemistry-t5-base-augm"

# What each class imports from the llm extra. Tokenizer packages (sentencepiece, protobuf)
# are left to Transformers, which names them when a model's tokenizer needs them.
_ENCODER = ("transformers", "laplacekit_transformers")
_REGRESSOR = (*_ENCODER, "peft")


def _require_extra(who: str, modules: tuple[str, ...]) -> None:
    """Raise an ImportError that says how to install the `llm` extra, if a module is missing.

    Only the checked module itself being missing is reported so. A module that is
    installed but fails to import, a missing dependency of its own included, raises its
    own error.
    """

    for module in modules:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as e:
            if e.name not in (None, module) and not module.startswith(f"{e.name}."):
                raise

            raise ImportError(
                f"{who} needs the llm extra ({module} is missing): "
                'pip install "laplacekit-bayesopt[llm]"'
            ) from e


Pooling = Literal["mean", "last", "first"]


class TextEncoder(nn.Module):
    """A pretrained language model that turns each text into one vector.

    An encoder reads the text both ways and its last hidden states are averaged over the
    real tokens. A decoder reads it left to right, so the last token has seen the whole
    text and its hidden state is taken. Dropout is off.

    Args:
        model: A Hugging Face model name or path.
        pooling: How the hidden states become one vector: `"mean"` over the real tokens,
            the `"last"` real token, or the `"first"` token. `None` takes `"mean"` for an
            encoder and `"last"` for a decoder.
        prompt: Puts each text into a sentence before tokenizing, either a template with
            `{}` where the text goes (`"The redox potential of {} is"`) or a function.
            `None` tokenizes the texts as they are.
        max_length: Truncate longer texts to this many tokens. `None` keeps them whole.

    Raises:
        ImportError: The `llm` extra isn't installed.
    """

    def __init__(
        self,
        model: str = T5CHEM,
        *,
        pooling: Pooling | None = None,
        prompt: str | Callable[[str], str] | None = None,
        max_length: int | None = None,
    ) -> None:
        _require_extra("TextEncoder", _ENCODER)
        super().__init__()

        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from transformers.models.auto.modeling_auto import MODEL_FOR_MASKED_LM_MAPPING_NAMES

        if isinstance(prompt, str) and "{}" not in prompt:
            raise ValueError(f"The prompt needs a {{}} where the text goes, got {prompt!r}")

        with _quiet():
            config = AutoConfig.from_pretrained(model)
            backbone = AutoModel.from_pretrained(model, attn_implementation="eager")
            tokenizer: Any = AutoTokenizer.from_pretrained(model)

        # The decoder of an encoder-decoder has no part in a prediction per text.
        if config.is_encoder_decoder:
            backbone = backbone.get_encoder()

        # A model trained to fill in masked tokens reads both ways; any other reads left to right.
        decoder = not config.is_encoder_decoder and (
            config.model_type not in MODEL_FOR_MASKED_LM_MAPPING_NAMES
        )

        if decoder and tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        tokenizer.padding_side = "right"

        for m in backbone.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0

        self.tokenizer: Any = tokenizer
        self.backbone: Any = backbone
        self.attention: Literal["causal", "bidirectional"] = (
            "causal" if decoder else "bidirectional"
        )
        self.pooling: Pooling = pooling or ("last" if decoder else "mean")
        self.prompt = prompt
        self.max_length = max_length
        # ESM scales its token embeddings by each text's length, which it reads from the
        # 2-D padding mask, so it gets that mask in its embedding layer.
        self._embeds_read_mask = config.model_type == "esm"
        self.dim: int = config.d_model if hasattr(config, "d_model") else config.hidden_size

    def prepare(self, texts: Any) -> dict[str, Tensor]:
        """Put the texts into the prompt and tokenize them, padded on the right.

        Args:
            texts: A list of strings.

        Returns:
            `{"input_ids", "attention_mask"}`, each `[N, L]`, on the model's device.
        """

        texts = [str(t) for t in texts]

        if isinstance(self.prompt, str):
            texts = [self.prompt.format(t) for t in texts]
        elif self.prompt is not None:
            texts = [self.prompt(t) for t in texts]

        out = self.tokenizer(
            texts,
            padding=True,
            truncation=self.max_length is not None,
            max_length=self.max_length,
            return_tensors="pt",
        )

        device = next(self.backbone.parameters()).device

        return {
            "input_ids": out["input_ids"].to(device),
            "attention_mask": out["attention_mask"].to(device),
        }

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """One vector per tokenized text, `[N, d]`."""

        dtype = next(self.backbone.parameters()).dtype
        mask = lk.transformers.attention_mask_4d(attention_mask, dtype, attention=self.attention)

        if self._embeds_read_mask:
            x = self.backbone.embeddings(input_ids=input_ids, attention_mask=attention_mask)
            h = self.backbone(inputs_embeds=x, attention_mask=mask).last_hidden_state
        else:
            h = self.backbone(input_ids=input_ids, attention_mask=mask).last_hidden_state

        if self.pooling == "first":
            return h[:, 0]

        if self.pooling == "last":
            # Padding is on the right, so the last real token sits at length - 1.
            idx = (attention_mask.sum(1) - 1).view(-1, 1, 1).expand(-1, 1, h.shape[-1])
            return h.gather(1, idx).squeeze(1)

        w = attention_mask.unsqueeze(-1).to(h)

        return (h * w).sum(1) / w.sum(1)

    @torch.no_grad()
    def embed(self, texts: Any, batch_size: int = 64) -> Tensor:
        """The vectors of the texts, as fixed features.

        Args:
            texts: A list of strings.
            batch_size: Texts per forward pass.

        Returns:
            The features, `[N, d]`.
        """

        self.eval()
        texts = list(texts)

        return torch.cat(
            [
                self(**self.prepare(texts[i : i + batch_size]))
                for i in range(0, len(texts), batch_size)
            ]
        )


class LoRARegressor(nn.Module):
    """A pretrained language model with LoRA adapters and an MLP head, on texts.

    A `TextEncoder` turns each text into one vector and the head maps it to the outcomes.

    To change how the vector is made, for a model this class does not handle, subclass it
    and override `features`.

    Args:
        model: A Hugging Face model name or path.
        num_outputs: The number of outcomes.
        pooling: As in `TextEncoder`.
        prompt: As in `TextEncoder`.
        rank: The LoRA rank.
        alpha: The LoRA scale.
        target_modules: The layers that get adapters. `None` takes the attention's query
            and value layers: those `peft` knows for the architecture, or else the layers
            named `query` and `value`, `q` and `v`, or `q_proj` and `v_proj`.
        hidden: Units in each of the head's two hidden layers.
        max_length: As in `TextEncoder`.

    Raises:
        ImportError: The `llm` extra isn't installed.
    """

    def __init__(
        self,
        model: str = T5CHEM,
        num_outputs: int = 1,
        *,
        pooling: Pooling | None = None,
        prompt: str | Callable[[str], str] | None = None,
        rank: int = 4,
        alpha: int = 16,
        target_modules: tuple[str, ...] | None = None,
        hidden: int = 100,
        max_length: int | None = None,
    ) -> None:
        _require_extra("LoRARegressor", _REGRESSOR)
        super().__init__()

        from peft import LoraConfig, get_peft_model

        self.encoder = TextEncoder(model, pooling=pooling, prompt=prompt, max_length=max_length)
        backbone = self.encoder.backbone
        targets = None if target_modules is None else list(target_modules)

        # peft knows the attention layers of the common architectures; for the others,
        # look for the usual names.
        if targets is None and backbone.config.model_type not in _peft_targets():
            targets = _attention_layers(backbone)

            if targets is None:
                raise ValueError(
                    f"Cannot tell which layers of {model!r} get adapters. Pass their names "
                    "as target_modules, such as the attention's query and value layers."
                )

        lora = LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets)

        with warnings.catch_warnings():
            # peft sets this itself for GPT-2's layers and says so.
            warnings.filterwarnings("ignore", message="fan_in_fan_out")
            self.encoder.backbone = get_peft_model(backbone, lora)

        # The head takes the backbone's dtype, whatever torch's default dtype is.
        dtype = next(backbone.parameters()).dtype
        self.head = nn.Sequential(
            nn.Linear(self.encoder.dim, hidden, dtype=dtype),
            nn.Tanh(),
            nn.Linear(hidden, hidden, dtype=dtype),
            nn.Tanh(),
            nn.Linear(hidden, num_outputs, dtype=dtype),
        )
        self.default_trainer = LoRAFinetune()

    def prepare(self, texts: Any) -> dict[str, Tensor]:
        """Tokenize the texts, as `TextEncoder.prepare` does."""

        return self.encoder.prepare(texts)

    def features(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """The vector of each tokenized text, `[N, d]`, that the head takes."""

        return self.encoder(input_ids, attention_mask)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """The outcomes `[N, m]` of the tokenized texts."""

        return self.head(self.features(input_ids, attention_mask))


@dataclasses.dataclass(frozen=True)
class LoRAFinetune:
    """Fine-tune the adapters and the head, then the head alone, then fit the Laplace approximation.

    This is the training of Kristiadi et al. 2024: AdamW on the mean squared error, first
    on the adapters and the head together, then on the head with the adapters frozen.
    The Laplace approximation then covers the adapters and the head
    (`lk.transformers.laplace_lora`), and the marginal likelihood tunes the prior.

    The noise is fixed by default. With a few dozen outcomes and a million parameters, the
    marginal likelihood explains the outcomes away as noise if it may tune it too.

    Args:
        epochs: Passes over the data, adapters and head together.
        head_epochs: Passes over the data, head alone.
        lr: The head's learning rate.
        adapter_lr: The adapters' learning rate.
        weight_decay: AdamW's weight decay.
        batch_size: Texts per step.
        noise: The noise variance of the standardized outcomes. `None` tunes it.
        hessian_approx: As in `lk.transformers.laplace_lora`.
        prior: As in `lk.transformers.laplace_lora`.
    """

    epochs: int = 50
    head_epochs: int = 100
    lr: float = 1e-3
    adapter_lr: float = 3e-4
    weight_decay: float = 5e-4
    batch_size: int = 20
    noise: float | None = 1e-3
    hessian_approx: Any = None
    prior: Any = dataclasses.field(default_factory=lk.priors.Isotropic)

    def __call__(
        self, net: nn.Module, train_X: Any, train_Y: Tensor, *, train_Yvar: float | None
    ) -> LaplacePosterior[Any, Any, lk.Gaussian]:
        """Train `net` (a `LoRARegressor`) on the tokenized texts and fit the posterior.

        Args:
            net: The regressor. It is trained in place and left in eval mode.
            train_X: The tokenized texts, `{"input_ids", "attention_mask"}`.
            train_Y: The standardized outcomes, `[n, m]`.
            train_Yvar: The noise variance to keep fixed, or `None` for `noise`.

        Returns:
            The posterior over the adapters and the head.
        """

        _require_extra("LoRAFinetune", _REGRESSOR)
        net = cast(LoRARegressor, net)
        X, Y = train_X, train_Y
        n = Y.shape[0]
        head = list(net.head.parameters())
        ids = {id(p) for p in head}
        adapters = [p for p in net.parameters() if p.requires_grad and id(p) not in ids]

        # 1. Adapters and head together
        groups = [{"params": adapters, "lr": self.adapter_lr}, {"params": head, "lr": self.lr}]
        opt = torch.optim.AdamW(groups, weight_decay=self.weight_decay)
        _fit(lambda i: net(**_take(X, i)), Y, opt, self.epochs, self.batch_size, net)

        # 2. Head alone: the encoder is frozen, so its features are computed once
        with torch.no_grad():
            feats = torch.cat(
                [net.features(**_take(X, torch.arange(i, min(i + 64, n)))) for i in range(0, n, 64)]
            )

        opt = torch.optim.AdamW(head, lr=self.lr, weight_decay=self.weight_decay)
        _fit(lambda i: net.head(feats[i]), Y, opt, self.head_epochs, self.batch_size, net)

        var = train_Yvar if train_Yvar is not None else self.noise
        sigma = None if var is None else torch.tensor(math.sqrt(var), dtype=Y.dtype)
        task = lk.transformers.SequenceRegression(
            attention=None, likelihood=lk.Gaussian() if sigma is None else lk.Gaussian(sigma=sigma)
        )
        batches = [
            {**_take(X, torch.arange(i, min(i + 64, n))), "labels": Y[i : i + 64]}
            for i in range(0, n, 64)
        ]

        post = lk.transformers.laplace_lora(
            net, batches, task=task, hessian_approx=self.hessian_approx, prior=self.prior
        )

        return cast(LaplacePosterior[Any, Any, lk.Gaussian], post)


def _peft_targets() -> dict[str, Any]:
    from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

    return {k: v for k, v in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING.items() if v}


_ATTENTION_NAMES = (("query", "value"), ("q", "v"), ("q_proj", "v_proj"))


def _attention_layers(model: nn.Module) -> list[str] | None:
    names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}

    for pair in _ATTENTION_NAMES:
        if set(pair) <= names:
            return list(pair)

    return None


def _take(X: dict[str, Tensor], idx: Tensor) -> dict[str, Tensor]:
    return {k: v[idx] for k, v in X.items()}


def _fit(step: Any, Y: Tensor, opt: Any, epochs: int, batch_size: int, net: nn.Module) -> None:
    n = Y.shape[0]
    steps = epochs * math.ceil(n / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    net.train()

    for _ in range(epochs):
        order = torch.randperm(n)

        for i in range(0, n, batch_size):
            idx = order[i : i + batch_size]
            opt.zero_grad()
            nn.functional.mse_loss(step(idx), Y[idx]).backward()
            opt.step()
            sched.step()

    net.eval()


@contextlib.contextmanager
def _quiet() -> Generator[None]:
    """Keep `transformers` to errors and hide its "Loading weights" bar while loading.

    Its load reports are not for users. The Hub's download bars stay, so the first download
    of a large model still shows progress.
    """

    from transformers.utils import logging

    level = logging.get_verbosity()
    bar = getattr(logging, "_tqdm_active", None)
    logging.set_verbosity_error()

    if bar is not None:
        logging._tqdm_active = False

    try:
        yield
    finally:
        logging.set_verbosity(level)

        if bar is not None:
            logging._tqdm_active = bar
