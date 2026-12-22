"""Run the real-data study in docs/criteo_protocol.md and write outputs/criteo/.

    python run_criteo.py PATH/criteo-research-uplift-v2.1.csv.gz     # about 15 min

Get the file (311 MB, CC BY-NC-SA 4.0) from https://huggingface.co/datasets/criteo/criteo-uplift.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from adlab import criteo

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent / "outputs" / "criteo"
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def figures(R: dict, graded: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    colors = {"all 12 features": "#257de0", "6 of 12 hidden": "#c2570c"}
    methods = list(dict.fromkeys(graded.method))
    for j, (seen, g) in enumerate(graded.groupby("features", sort=False)):
        pos = np.arange(len(methods))[::-1] + (.14 if j == 0 else -.14)
        ax.errorbar(100 * g.mean_error, pos, xerr=100 * (g.ci_hi - g.mean_error), fmt="o" if j == 0 else "s",
                    color=colors[seen], capsize=3, label=f"methods see {seen}" if j == 0 else "6 of 12 features hidden")
    ax.axvline(0, color="#191919", lw=1, ls="--")
    ax.set_yticks(range(len(methods)), methods[::-1])
    ax.set_xlabel("Error against the randomized estimate (percentage points of visit rate)")
    ax.set_title("Undoing a planted bias in real ad data", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "planted_bias.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    T = R["targeting"]["visit"]
    for (name, c), color in zip(T["curves"].items(), ["#257de0", "#c2570c"]):
        ax.plot(np.linspace(0, 100, len(c)), 1000 * np.array(c), color=color, label=name)
    ax.plot([0, 100], [0, 1000 * T["effect"]], color="#5c5c5c", ls="--", label="random order")
    ax.set_xlabel("Users targeted, best first (%)")
    ax.set_ylabel("Extra visits per 1,000 users")
    ax.set_title("Who to show ads to: held-out half of the users", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "targeting.png", dpi=130)


def main(path: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        sys.exit(f"{path} is not the version named in the protocol")
    d = criteo.load(path)
    t = d.treatment.to_numpy() == 1
    R: dict = {"rows": len(d), "treated_share": float(t.mean()), "seed": criteo.SEED, "data_sha256": SHA256,
               "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                            "numpy": np.__version__, "pandas": pd.__version__}}
    step("1. balance")
    R["balance"] = criteo.balance(d)
    step("2. effect of being eligible for ads")
    R["effects"] = {}
    tenth = np.random.default_rng(criteo.SEED).integers(0, 10, len(d))
    for outcome in ("visit", "conversion"):
        y = d[outcome].to_numpy(dtype="float64")
        R["effects"][outcome] = {
            "difference": criteo.difference(y, t),
            "aipw_boosted": criteo.aipw_known_share(d, y, t),
            "aipw_logistic": criteo.aipw_known_share(d, y, t, criteo.logistic),
            "tenths": [criteo.difference(y[tenth == k], t[tenth == k])["estimate"] for k in range(10)]}
    adjusted = criteo.holm([R["effects"][o]["difference"]["p"] for o in R["effects"]])
    for o, p in zip(R["effects"], adjusted):
        R["effects"][o]["holm_p"] = p
    step("3. exposed against unexposed")
    R["exposure"] = {o: criteo.exposure_comparison(d, o) for o in ("visit", "conversion")}
    step("4. planted bias")
    errors = criteo.planted_bias(d, R["effects"]["visit"]["difference"]["estimate"])
    graded = criteo.grade(errors)
    errors.to_csv(OUT / "planted_bias_samples.csv", index=False)
    graded.to_csv(OUT / "planted_bias.csv", index=False)
    step("5. targeting")
    R["targeting"] = {o: criteo.targeting(d, o) for o in ("visit", "conversion")}
    step("6. added after seeing the results: does the assignment share vary with the features?")
    M = criteo.modelled_share(d)
    psi = {o: M[o].pop("psi") for o in ("visit", "conversion")}
    regraded = criteo.grade(errors.assign(error=errors.estimate - M["visit"]["treated"]["estimate"]))
    regraded.to_csv(OUT / "planted_bias_posthoc.csv", index=False)
    R["posthoc"] = {"imbalance_z": criteo.imbalance_z(d), "aipw_modelled_share": M,
                    "targeting": {o: criteo.targeting(d, o, terms=psi[o]) for o in psi}}
    for r in R["posthoc"]["targeting"].values():
        del r["curves"]
    figures(R, graded)
    (OUT / "results.json").write_text(json.dumps(R, indent=1), "utf-8")
    step(f"done -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
