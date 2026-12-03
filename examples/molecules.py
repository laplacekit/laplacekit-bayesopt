"""Find the molecule with the lowest redox potential, with a LoRA-finetuned T5Chem as surrogate.

The Redox-MER dataset of lapeft-bayesopt: 1407 molecules, as SMILES, with their redox
potentials (Ered). We start from 10 random molecules and, in each round, evaluate the one
with the highest expected improvement. This is the setup of Kristiadi et al. 2024, "A Sober
Look at LLMs for Material Discovery".

Needs `pip install "laplacekit-bayesopt[llm]" pandas`. The model (about 1 GB) and the
dataset are downloaded on the first run.
"""

import pandas as pd
import torch

from laplacekit_bayesopt import LaplaceDiscreteSurrogate
from laplacekit_bayesopt.discrete_acqf import expected_improvement
from laplacekit_bayesopt.llm import LoRARegressor

torch.manual_seed(0)

ROUNDS = 5
DATA = (
    "https://raw.githubusercontent.com/wiseodd/lapeft-bayesopt/master/examples/data/redox_mer.csv"
)

df = pd.read_csv(DATA).sample(300, random_state=0)  # fewer molecules, so it runs on a CPU
smiles = df["SMILES"].tolist()
y = df["Ered"].to_numpy()

seen = torch.randperm(len(smiles))[:10].tolist()

for i in range(ROUNDS):
    model = LaplaceDiscreteSurrogate(
        LoRARegressor(),
        [smiles[j] for j in seen],
        y[seen],
    )

    pending = [j for j in range(len(smiles)) if j not in seen]
    pred = model.predict([smiles[j] for j in pending])
    ei = expected_improvement(pred, best=y[seen].min(), maximize=False)
    seen.append(pending[ei.argmax()])

    print(
        f"round {i + 1}: Ered = {y[seen[-1]]:.3f}, "
        f"best = {y[seen].min():.3f} (lowest of all: {y.min():.3f})"
    )
