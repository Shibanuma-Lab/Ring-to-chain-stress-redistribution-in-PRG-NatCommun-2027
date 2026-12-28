# Molecular dynamics of polyrotaxane glass

This repository contains the annealing, uniaxial tensile simulation and analysis programs for a 100-chain polyrotaxane glass. Each polyethylene glycol (PEG) chain carries 106 cyclodextrin (CD) rings. The reference cell contains 3,293,200 atoms.

| Stage | Start here | Main products |
| --- | --- | --- |
| 1 | [Prepare and anneal the model](1_anneal/README.md) | Threading checks, density history, `Step10-final.data` |
| 2 | [Stretch along x](2_tensile/README.md) | Atomic trajectory, thermodynamic log, final structure |
| 3 | [Analyze a completed run](3_postprocess/README.md) | Engineering stress, CD and PEG structure, XRD and images |

The archive contains code and force-field settings. Supply the initial full-style LAMMPS data file or bring the outputs of a completed run. The inputs and scripts assume the molecule numbering, atom types and topology of this model.

## Environment

The examples use Bash on Linux. Use a Python environment with NumPy, SciPy, pandas and Matplotlib for numerical analysis. PyVista, VTK and Pillow are needed only for rendering. A C++17 compiler is needed for full-molecule radii of gyration.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install "numpy>=1.22" scipy pandas matplotlib
# Optional rendering packages
python3 -m pip install pyvista vtk pillow
```

For annealing, use an environment with `mpi4py` and the Python module and shared library from a compatible MPI-enabled LAMMPS build. The supplied annealing script enables the GPU package. The tensile input uses the LAMMPS executable with `stress/tally` support. See each simulation guide for its requirements. Analysis of existing files does not require LAMMPS.

## Workspace

Run this block from the repository root in each new shell. Choose a fresh `RUN` directory on a volume with room for the trajectory and extracted coordinates. The reference dump alone occupies about 156 GB. Keep simulation output outside the checkout.

```bash
export ROOT="$PWD"
export POST="$ROOT/3_postprocess"
export RUN="$HOME/prg-runs/run01"
export TRAJ="tensile-100chains_interaction_wise.lammpstrj"
mkdir -p "$RUN/anneal" "$RUN/tensile"
```

Use the same variables throughout the guides. For another simulation, change `RUN` to avoid mixing frames or overwriting results. The examples use four MPI ranks as a starting point. Adjust the launcher and rank count to your installation.

### Starting from existing results

Place the following files from **one simulation** together in `$RUN/tensile/`. Symbolic links also work. Go directly to the [analysis guide](3_postprocess/README.md) and run only the branches you need.

| File | Used for |
| --- | --- |
| `Step10-final.data` | Equilibrated structure, atomic masses and bonds for Rg, XRD input |
| `tensile-100chains_interaction_wise.lammpstrj` | PEG and CD coordinates, atomic stress, full-molecule Rg |
| `log.lammps` | Group energies and forces, global pair stresses |

## Conventions

- PEG molecule IDs are `1 + 107 × (chain_id − 1)`. The following 106 molecules are CDs. Chain IDs run from 1 to 100.
- LAMMPS uses `real` units. Lengths are in Å, time in fs, energy in kcal/mol and pressure in atm. Engineering stress outputs use MPa.
- Engineering strain is `Lx/Lx(0) − 1`. For this protocol, frame 0 is the starting state, frame 200 is strain 1 and frame 400 is strain 2. A frame index and a LAMMPS timestep differ by a factor of 500.
