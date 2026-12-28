# Full-molecule radius of gyration

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

For Fig. 7a, use the mass-weighted radius of gyration of each PEG molecule, including hydrogens and end groups. Each molecule has 5,160 atoms. CD atoms are excluded. [recalculate_rg.cpp](recalculate_rg.cpp) unwraps coordinates along bonded paths in the periodic box and also reports three comparison radii.

## Prepare and run

Complete [backbone extraction and analysis](../README.md#extract-and-measure-the-backbone). Keep `Step10-final.data`, the trajectory, the first extracted backbone frame and `chain_structure_from_extracted/chain_metrics.csv` together in the run layout. Install NumPy, pandas and Matplotlib, and use a C++17 compiler.

```bash
cd "$RUN/tensile"
rgdir=tensile_results/rg_feasibility
mkdir -p "$rgdir"
cp "$POST/chain_structure/rg/check_rg_inputs.py" "$POST/chain_structure/rg/summarize_rg.py" "$rgdir/"
python3 "$rgdir/check_rg_inputs.py"
g++ -O3 -std=c++17 "$POST/chain_structure/rg/recalculate_rg.cpp" -o "$rgdir/recalculate_rg"
"$rgdir/recalculate_rg" . "$rgdir" > "$rgdir/recalculation.log" 2>&1
python3 "$rgdir/summarize_rg.py"
```

1. [check_rg_inputs.py](check_rg_inputs.py) reads topology and frame 0, independently computes the initial mass-weighted mean and writes `input_audit.json`.
2. The executable accepts `BASE OUTPUT [MAX_FRAMES]`. The current directory is the base. The output directory must exist. The program expects 3,293,200 atoms, an orthogonal periodic box and dump columns starting with `id mol type x y z` followed by additional columns.
3. [summarize_rg.py](summarize_rg.py) checks the independent result and the backbone geometry. It requires `COMPLETE frames=401` in the captured log. A short test with `MAX_FRAMES` cannot supply the final summary.

## Read the results

Use `rg_chain_values.csv → Rg_full_mass_A` for individual chains and `rg_strain_summary.csv` for means and standard deviations in Å. Inspect `frame_validation.csv` and `comparison_metrics.json` for consistency checks. The program also writes comparison plots and individual chain histories.

[calculate_statistics.py](calculate_statistics.py) is shared across all four chain metrics. Follow the [joint statistics instructions](../README.md#joint-statistics) after completing both the Rg and extension workflows.
