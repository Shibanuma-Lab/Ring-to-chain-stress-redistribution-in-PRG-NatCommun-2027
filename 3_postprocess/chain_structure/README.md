# PEG chain structure

[Project setup](../../README.md#workspace) · [Parent guide](../README.md)

Follow one chain across strain using its sequential ID (1–100). The PEG molecule ID in LAMMPS is `1 + 107 × (chain_id − 1)`. The chain metrics table labels the sequential ID `mol_id`. Keep the default numbering for every step below.

## Extract and measure the backbone

After the project workspace setup, run these commands once for all four metrics.

```bash
cd "$RUN/tensile"
python3 "$POST/chain_structure/extract_peg_chain_coords_from_lammpstrj.py" \
  "$TRAJ" --molecules-per-chain 107 --workers 1
python3 "$POST/chain_structure/p2_l/analyze_peg_chain_structure.py" --axis x
```

The [extractor](extract_peg_chain_coords_from_lammpstrj.py) sorts PEG atoms by ID, trims 35 atoms at the start and 29 at the end, retains atom types 5 and 73 and reconstructs continuous backbone coordinates. Each reference frame contains 100 chains of 2,184 backbone atoms each. Increase `--workers` if memory permits.

- `peg_chain_coords_from_lammpstrj/` contains files with frame and timestep metadata followed by `chain_id atom_id atom_type x y z`. Keep the default filenames for Rg.
- `chain_structure_from_extracted/chain_metrics.csv` holds one row per chain per frame, or 40,100 rows for the reference run.
- `chain_structure_from_extracted/frame_summary.csv` holds one row per frame.

## Select a metric

| Quantity | Source | Next step |
| --- | --- | --- |
| [P₂,L](p2_l/README.md) | `P2_weighted` | Already in the chain metrics |
| [Sconf](s_conf/README.md) | `S` | Already in the chain metrics |
| [Full PEG Rg](rg/README.md) | `Rg_full_mass_A` | Run the topology audit, C++ calculation and summary |
| [Relative extension εLc](epsilon_lc/README.md) | `epsilon_Lc` | Prepare [engineering stress](../eng_stress_calculate/README.md), then normalize each chain's `Lc` |

The backbone analyzer in `p2_l/`, `s_conf/` and `epsilon_lc/` is identical. Running it once produces all three backbone inputs. The `Rg` in its table uses equal weights on backbone atoms. Use the separate full-molecule program for Fig. 7a.

## Joint statistics

Complete the Rg and extension guides first. All four copies of `calculate_statistics.py` read the same three per-chain tables and check the Rg and extension summaries. Run one copy, once, in the layout below. Use NumPy 1.22 or later and pandas.

```bash
cd "$RUN/tensile"
stats=tensile_results/chain_distribution_statistics
mkdir -p "$stats"
cp "$POST/chain_structure/rg/calculate_statistics.py" "$stats/"
python3 "$stats/calculate_statistics.py"
```

The program requires chain IDs 1–100 at every timestep from 0 to 200000 in increments of 500. It computes mean, sample SD, mean ± SD, extrema and linearly interpolated 5th, 10th, 90th and 95th percentiles at each strain.

Look in `$stats` for `Rg_statistics.csv`, `P2_L_statistics.csv`, `S_conf_statistics.csv`, `epsilon_Lc_statistics.csv` and `all_parameters_statistics.csv`. Check for the completion message and a fresh `validation.json`. The program writes the CSVs before the last consistency checks.
