# Prepare and anneal the threaded model

[Project setup](../README.md#workspace) · [Parent guide](../README.md)

This stage produces the equilibrated structure for [tensile loading](../2_tensile/README.md) and [simulated XRD](../3_postprocess/simulated_xrd/README.md). Set the workspace variables in the project guide first.

## Prepare the input

Supply a periodic orthogonal LAMMPS `atom_style full` model with 100 PEG molecules, 5,160 atoms per PEG and 262 atoms per CD. The model must use the atom ordering and molecule assignments expected by [check_cd_threading.py](check_cd_threading.py). The scripts assume an already assembled, threaded system.

If you already have the locally bent structure, put it in `$RUN/anneal/` as `prg_chains_100_separate_local_bend_new.data` and skip the optimization. Otherwise, place your near-straight model there as `initial.data` and run the following with NumPy and SciPy.

```bash
cd "$RUN/anneal"
python3 "$ROOT/1_anneal/optimize_local_bend.py" initial.data \
  -o prg_chains_100_separate_local_bend_new.data
```

[optimize_local_bend.py](optimize_local_bend.py) bends the chains to improve spacing and checks for newly missing or multiple ring crossings. It preserves the topology and refuses to overwrite an existing output. It imports the threading checker from the same directory.

To inspect individual ring crossings before annealing, run the checker separately.

```bash
cd "$RUN/anneal"
python3 "$ROOT/1_anneal/check_cd_threading.py" \
  prg_chains_100_separate_local_bend_new.data --output-dir threading_check
```

Review `threading_check/summary.json` and `threading_check/review.csv`. The checker uses six ring oxygen positions and tests where the assigned PEG passes through the aperture.

## Run the ten stages

Use an MPI-compatible Python environment with NumPy, `mpi4py` and the `lammps` Python module. The driver requests one GPU with `package gpu 1 neigh no` and `suffix gpu`. For a CPU-only run, disable both commands in a working copy of the driver. Use a build supporting the bonded styles, long-range Coulomb interactions and PPPM specified there.

```bash
cd "$RUN/anneal"
cp "$ROOT/1_anneal/system.in.settings" .
mpirun -np 4 python3 -u "$ROOT/1_anneal/python_with_lammps_mpirun_procedure.py" \
  > output.log 2>&1
```

The [driver](python_with_lammps_mpirun_procedure.py) reads the model and [force-field coefficients](system.in.settings) from the working directory. It minimizes the structure and runs NPT stages up to 1,000 K and 28,000 atm, then returns to 300 K and 1 atm. Edit `stages` and `DEFAULT_STAGE_SETTINGS` to change the schedule.

Density is sampled every 50 steps at 0.5 fs per step. The driver fits the last 401 samples and advances when the absolute density slope stays below 0.001 g cm⁻³ ps⁻¹ for 200 checks. A global limit of 2,000,000 steps can stop the schedule early.

## Check completion

- Inspect `output.log` for each stage's completion reason and the cumulative time. A stage can write its structure even if the step limit was reached.
- `anneal_ws1_0402_10chains.lammps` records the thermodynamic history. The historical filename is fixed for this 100-chain run. Divide `Time` by 1,000 for ps and multiply `Press` by 0.101325 for MPa.
- `Step1-final.data` through `Step10-final.data` store stage endpoints. Confirm that Step 10 stabilized before using its file downstream.
