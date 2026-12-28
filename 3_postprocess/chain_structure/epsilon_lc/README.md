# Relative backbone extension

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

The quantity εLc measures the change in a chain's contour length relative to its own initial length. For chain i the definition is `[Lcᵢ(ε) − Lcᵢ(0)] / Lcᵢ(0)`. The analysis takes the mean across chains after normalization.

## Inputs

1. Run the [backbone workflow](../README.md#extract-and-measure-the-backbone) to obtain `chain_structure_from_extracted/chain_metrics.csv` with the `Lc` column.
2. Run [engineering stress](../../eng_stress_calculate/README.md) to obtain `interaction_component_eng_stress_from_lammpstrj.csv`. Stress is needed for the fits and plots in this program. The length ratio itself uses coordinates alone.

The local [backbone analyzer](analyze_peg_chain_structure.py) and [stress processor](process_lammpstrj_eng_stress.py) are copies of the programs in those guides. Reuse their outputs if already available.

## Run

Install NumPy, pandas, SciPy and Matplotlib. [recalculate_backbone.py](recalculate_backbone.py) uses its location to find both inputs. Copy it to the indicated directory first.

```bash
cd "$RUN/tensile"
backbone=tensile_results/backbone_path_feasibility
mkdir -p "$backbone"
cp "$POST/chain_structure/epsilon_lc/recalculate_backbone.py" "$backbone/"
python3 "$backbone/recalculate_backbone.py"
```

## Outputs

- `chain_relative_backbone_path.csv` contains 40,100 rows with `Lc_A`, `Lc0_A`, `delta_Lc_A`, `epsilon_Lc` and `epsilon_Lc_percent`. Fig. 8b uses the dimensionless `epsilon_Lc` column. All chains should start at zero.
- `strain_summary.csv` joins the 401 strain points with PEG engineering stress. `fit_results.json` and `fit_predictions.csv` describe the continuous two-line fits over ε = 0.4–2.0 used in Fig. 8c.
- For Fig. 8d, regress mean εLc on PEG stress over ε = 1.5–2.0. The program's additional `stress_vs_epsilon_Lc_linear` fit reverses these variables and uses the wider interval 0.4–2.0.

[calculate_statistics.py](calculate_statistics.py) is shared across all four chain metrics. Follow the [joint statistics instructions](../README.md#joint-statistics) after completing both the Rg and extension workflows.
