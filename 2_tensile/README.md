# Uniaxial tensile simulation

[Project setup](../README.md#workspace) · [Parent guide](../README.md)

[The LAMMPS input](tensile_100chains_stress_summary_interaction_wise.in) stretches the equilibrated cell along x at 300 K. A barostat controls y and z at zero target pressure. The strain rate is 10⁻⁵ fs⁻¹ and the run lasts 200,000 steps.

## Requirements

Use an MPI-enabled LAMMPS executable with the force-field styles in the input, PPPM, `compute group/group` and `compute stress/tally` (TALLY package). The reference log records LAMMPS 2 Aug 2023, Update 3. The commands below use the CPU executable `lmp` on your PATH. Check the available styles with `lmp -h`.

Use the [annealing output](../1_anneal/README.md) with its original molecule IDs. [groups_PEG_CD.in](groups_PEG_CD.in) lists the 100 PEG molecule IDs explicitly. [system.in.settings](system.in.settings) provides the interaction coefficients. Changing only `numchains` will not regenerate the groups.

## Run

After the project workspace setup, use a fresh tensile directory. If you supplied an equilibrated structure directly, skip the first copy and keep its name `Step10-final.data`.

```bash
cd "$RUN/tensile"
cp "$RUN/anneal/Step10-final.data" .
cp "$ROOT/2_tensile/system.in.settings" "$ROOT/2_tensile/groups_PEG_CD.in" .
mpirun -np 4 lmp -in "$ROOT/2_tensile/tensile_100chains_stress_summary_interaction_wise.in" \
  > screen.log 2>&1
```

The input reads filenames relative to the current directory. Keep the default LAMMPS log name so that the analysis commands can find it.

| Output | Sampling | Downstream use |
| --- | --- | --- |
| `log.lammps` | Every 50 steps, 4,001 samples including step 0 | Pair and reciprocal-space group energies, forces and global stresses |
| `tensile-100chains_interaction_wise.lammpstrj` | Every 500 steps, 401 frames including step 0 | Positions and xx stress contributions |
| `restart.tensile_x.1` and `restart.tensile_x.2` | Alternating restart files | Recovery checkpoints |
| `tensile-final.data` | End of the run | Final configuration |

Check that the log reaches step 200000 and strain 2 before running the [full analysis](../3_postprocess/README.md). Preserve the original dump column names and order. In particular, `dump_modify` labels the three pair tally columns for the stress reader. Keep the starting structure alongside the trajectory for topology-based analysis.
