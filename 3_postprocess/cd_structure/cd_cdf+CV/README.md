# Distribution of CD counts in fixed-size voxels

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

[analyze_cd_voxels.py](analyze_cd_voxels.py) measures spatial variation in ring density for Figs. 5a and 5b. It needs NumPy, plus Matplotlib for plots. Run the [CD center extractor](../README.md#extract-coordinates) first and include exactly one frame 0.

```bash
cd "$RUN/tensile"
python3 "$POST/cd_structure/cd_cdf+CV/analyze_cd_voxels.py" \
  --input-dir cd_centers_from_lammpstrj --output-dir voxel_results \
  --div 10 --selected-strains 0 0.25 0.5 0.75 1 1.25 1.5 1.75 2
```

The initial shortest box length divided by `--div` sets a constant voxel edge. Each frame uses complete voxels starting at the current lower box bounds. Centers outside this grid are excluded. The script records the excluded count in `n_cd_dropped`. It computes strain from changes in the x box length.

| File in `voxel_results/` | How to use it |
| --- | --- |
| `cdf_by_strain.csv` | Plot `cdf` against `cd_number` at each selected strain. It is the fraction of voxels containing at most that many CD centers |
| `voxel_metrics_by_strain.csv` | Plot `cv` against `strain`. CV is the population standard deviation of counts divided by their mean |
| `cdf_selected_strains.png` and `population_mean_cv.png` | Preview the distributions and trends |

The space-separated `--selected-strains` values affect the plot. Both CSVs include every input frame. Use `--no-plots` for tables only.
