# Analyze a tensile run

[Project setup](../README.md#workspace) · [Parent guide](../README.md)

Set `ROOT`, `POST`, `RUN` and `TRAJ` using the [workspace instructions](../README.md#workspace). Each example runs from `$RUN/tensile`. For a simulation already on disk, create links to the required files there or choose the matching `RUN`. Preserve the original filenames and keep one trajectory per directory.

## Choose an analysis

| Goal | Where to start | Inputs |
| --- | --- | --- |
| XRD, Fig. 2a | [Simulated XRD](simulated_xrd/README.md) | Equilibrated data file only |
| Total, PEG and CD stresses, Fig. 3 | [Engineering stress](eng_stress_calculate/README.md) | Trajectory and log |
| CD distribution and coordination, Figs. 5 and 6a | [CD centers](cd_structure/README.md), then [CDF and CV](cd_structure/cd_cdf+CV/README.md) or [RDF and coordination](cd_structure/cd_rdf+coordinate/README.md) | Trajectory |
| CD pair energy, Fig. 6b | [Group energies](cd_structure/cd_interaction_energy/README.md) | Log only |
| PEG structure, Figs. 7 and 8 | [Chain workflow](chain_structure/README.md) | Trajectory, topology and stress table |
| Whole-cell images | [Visualization](visualization/README.md) | PEG coordinates, CD centers and normals at matching frames |

The group energy table has ten times the sampling frequency of the trajectory. Join its `Step` column to the stress table's `Timestep` and the structural tables' `timestep`. Matching row numbers would pair different physical states.

## Files used by the chain programs

Run [engineering stress](eng_stress_calculate/README.md) and [PEG extraction](chain_structure/README.md) first. Then run [Rg](chain_structure/rg/README.md), [relative extension](chain_structure/epsilon_lc/README.md) and [joint statistics](chain_structure/README.md#joint-statistics). The guides create this layout under `$RUN/tensile`.

```text
Step10-final.data
tensile-100chains_interaction_wise.lammpstrj
log.lammps
interaction_component_eng_stress_from_lammpstrj.csv
peg_chain_coords_from_lammpstrj/
chain_structure_from_extracted/
tensile_results/
├── rg_feasibility/
├── backbone_path_feasibility/
└── chain_distribution_statistics/
```

Several programs resolve paths relative to their own file. The examples copy just those scripts to the run directory before execution. Use real copies for these scripts because `Path.resolve()` follows symbolic links.

For a quick check, use `--max-frames 1` with the coordinate extractors and a separate output directory. Full statistical summaries expect 401 frames. For non-interactive Matplotlib plots on a server, set `export MPLBACKEND=Agg`.
