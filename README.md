# Physics-Informed Machine Learning for Sub-6 GHz 5G Patch Antenna Design

Code and data for the article

> S. A. Omer, "Physics-Informed Machine Learning for Rapid Design of Sub-6 GHz 5G Patch Antennas: A Hybrid Surrogate Framework Validated on Measured Data with a 3.5 GHz (n78) Case Study," manuscript, 2026.

## What is in this repository

| Path | Content |
|---|---|
| `src/physics.py` | Analytical transmission-line model of the rectangular microstrip patch (Balanis 2016, Hammerstad 1975): resonant frequency, bandwidth, edge resistance, inset feed, classical synthesis |
| `tests/test_physics.py` | Checks the model against Balanis Examples 14.1 and 14.3 |
| `data/measured_patches.csv` | 15 **measured** rectangular patches from Chang et al. (1986), Carver (1979) and Kara (1996), with sources |
| `experiments/run_all.py` | The complete pipeline: dataset, 8 ML regressors × 2 feature sets × 5 seeds, learning curves, permutation importance, hybrid correction on measured data (leave-one-out), inverse design, 3.5 GHz case study, figures |
| `results/` | Every CSV/JSON number reported in the paper, plus the run log |
| `figures/` | 300-dpi figures used in the paper |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_physics.py
python experiments/run_all.py       # about 6 minutes on a 2-core laptop
```

All random processes are seeded (`SEED = 2026`), so the numbers in `results/` are reproduced exactly with the package versions in `requirements.txt`.

## Software used

Python 3.13, NumPy, SciPy, pandas, scikit-learn 1.9, Matplotlib. No commercial electromagnetic solver was used. The analytical model stands in for a full-wave solver (HFSS, CST or the open-source openEMS); the same pipeline works unchanged if `make_dataset()` is fed by full-wave simulations, and a full-wave check of the final 3.5 GHz design is listed as future work in the paper.

## Upload to GitHub

```bash
git init
git add .
git commit -m "Code and data for 5G patch antenna ML article"
git branch -M main
git remote add origin https://github.com/shokhan-ali/ai-5g-patch-antenna-design.git
git push -u origin main
```
(Create the empty repository `ai-5g-patch-antenna-design` on github.com first.)

## License

MIT (code). The measured data are reproduced from the cited publications for research purposes; cite the original sources when you reuse them.
