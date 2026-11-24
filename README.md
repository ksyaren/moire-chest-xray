# Moiré in Smartphone Photographs of Chest X-Rays

Simulation, measured impact and robust training.

When a chest X-ray is photographed from a monitor, the display's subpixel grid is resampled by the
camera's Bayer sensor and aliasing produces moiré. This repository contains:

1. **A physically based screen-to-camera moiré simulator** (`src/moire_simulator.py`) whose moiré
   frequencies are checked against aliasing theory in the Fourier domain.
2. **A measurement pipeline** that aligns real smartphone photos (CheXphoto) with their digital
   originals (CheXpert) and estimates how much of a classifier's performance drop is due to moiré.
3. **Robust-training experiments** comparing no augmentation, standard augmentation, CheXphoto-style
   line overlays, formula-based moiré and simulator-based moiré.

> **Data are not included.** CheXpert and CheXphoto are distributed by the Stanford AIMI Center under
> a research use agreement. Obtain access yourself, then run the download scripts below.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
nbstripout --install          # notebook outputs are stripped before every commit
```

## Reproducing the data split

| Step | Command | Output |
|---|---|---|
| 1 | `python scripts\02_veri_indir.py ...` (see script header) | `data/chexphoto/` |
| 2 | `python scripts\05_chexpert_etiket.py` | `data/chexpert/meta/` |
| 3 | `python scripts\06_chexpert_goruntu_indir.py --mod eslesik` and `--mod egitim` | `data/chexpert/` |
| 4 | `python scripts\07_splits.py` | `data/splits.csv` |
| 5 | `python scripts\08_veri_ozeti.py` | `results/veri_ozeti.md` (Table 1 + audit) |

Expected `splits.csv` MD5: `7c1d18458e61d3e99b7fa53f1f60cf8a` (seed 42).

- Patient-level split; no patient is shared between train, validation and test (audited).
- CheXphoto photographs are used **only for testing**.
- The evaluation protocol was fixed before running experiments: [`docs/degerlendirme_protokolu.md`](docs/degerlendirme_protokolu.md).

## Repository layout

```
src/        simulator and shared code
scripts/    numbered, re-runnable data and analysis scripts
notebooks/  experiments (outputs stripped)
results/    aggregate tables (no images)
figures/    paper figures (figures/private/ is not committed)
docs/       protocol and notes
```

## License

Code: MIT (see `LICENSE`). Datasets keep their original licenses and are not redistributed.
