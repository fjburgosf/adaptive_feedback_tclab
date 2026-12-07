# adaptive_feedback_tclab

Analysis code and experimental records for the article *Separating a learned residual from adaptive multimodel feedback in delayed temperature tracking on TCLab* (B. J. Salas Altahona, J. Ceballos and F. J. Burgos Flórez; Escuela de Pregrado, Dirección Académica, Vicerrectoría de Sede, Universidad Nacional de Colombia, Sede La Paz, Cesar, Colombia).

The repository reproduces every table and figure of the article, and the additional tables of `extended_methods.md`, from the simulation results, hardware traces and acquisition metadata of the study. Each value reported in the article is checked by an assertion in the script, and the eight complete T04 traces are checked against the SHA-256 hashes stored in their run metadata.

## Contents

| Path | Content |
| --- | --- |
| `reproduce_results.py` | Recomputes Tables 1–5 and Figures 1–4 of the article and the additional Tables A1–A12. |
| `extended_methods.md` | Extended methods (observer and residual policy, simulator, identification, reference controllers, outcome conventions) and additional Tables A1–A12. |
| `data/` | Records used by the script (all inputs are inside this folder). |
| `output/` | Created when the script runs: `tables/` (one CSV per table), `tables.json` and `figures/` (EPS and PNG). |

## Study components and records

The study compares an adaptive multimodel controller, with and without a bounded learned residual, against the baseline PI, NMPC, SAC and NMPC–SAC controller implementations and their modified variants.

| Component | Records in `data/` |
| --- | --- |
| 600 s baseline development campaign (four repeats per condition of the baseline PI, NMPC, SAC and NMPC–SAC implementations) | `baseline_600s/baseline_600s_replicates.csv` |
| 500 s constant-setpoint development campaigns (initial candidates, delay-aware NMPC, fine-tuned SAC and the eight-condition common cohort) | `runs/pilot/70a661f5bc16`, `runs/pilot/2bc939f11f86`, `runs/pilot/0ebcff2cbb92`, `runs/pilot/e815b87eef6d` |
| 1700 s simulation benchmark (seven thermal scenarios, five matched noise realizations) | `simulation_1700s/` |
| Residual ablation (multimodel controller with and without the residual on the matched benchmark and the two reserved banks) | `residual_ablation/` |
| Identified models of units T01–T04 and simulated tracking on each model | `identified_models/` |
| Hardware experiments on T01, T02 and T04 (reference controllers) and T03 (pilot) | `runs/pilot/ba11f73b209d/hardware`, `runs/pilot/a288cd50cf30/hardware` |
| T04 campaign: complete-run metrics and every acquisition attempt, including the multimodel runs | `hardware_T04_campaign/`, `runs/pilot/f59197deb4a8`, `runs/pilot/725d3a466931`, `runs/pilot/20f15801f7e1`, `runs/pilot/ba11f73b209d/hardware/boards` |

Hardware traces are logged at 1 s with time, setpoint, T1, T2 and Q1. The run folders keep the identifiers assigned at acquisition, and the trace paths stored in the metadata are resolved relative to `data/`.

## Usage

Python 3.12 with NumPy and Matplotlib (`requirements.txt`).

```
pip install -r requirements.txt
python reproduce_results.py
```

The script reads `data/` by default. Set `TCLAB_DATA` to read the same layout from another location.

## Correspondence with the article

| Output | Article or extended methods |
| --- | --- |
| `Table_1.csv`, `Figure_1` | Complete-pair comparisons in the 500 s constant-setpoint evaluations |
| `Table_2.csv`, `Figure_2`, `Table_A2.csv` | 1700 s simulations across seven thermal scenarios |
| `Table_3.csv`, `Figure_3`, `Table_A4.csv` | Hardware pairs of original and modified controllers on T01, T02 and T04 |
| `Table_4.csv`, `Figure_4` | Complete T04 runs, including the multimodel controller with and without the residual |
| `Table_5.csv`, `Table_A5.csv`, `Table_A6.csv` | Identified models and simulated tracking on each model |
| `Table_A1.csv`, `Table_A3.csv` | Simulated scenarios and effect of enabling the residual in the three simulation banks |
| `Table_A7.csv` | 500 s common cohort of the development campaign |
| `Table_A8.csv` | 600 s baseline development campaign |
| `Table_A9.csv` | Thermal-condition indicators of the T04 runs (holding command and passive cooling) |
| `Table_A10.csv` | Paired bootstrap intervals and sign tests for the simulated comparisons |
| `Table_A11.csv` | Acquisition attempts of the T04 campaign |
| `Table_A12.csv` | Computation and sampling times of the complete T04 runs |

## Contact

Francisco Javier Burgos Flórez, fjburgosf@unal.edu.co, ORCID [0000-0002-5381-1398](https://orcid.org/0000-0002-5381-1398).
