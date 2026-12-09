import os, glob, sys, traceback, re
import numpy as np
import pandas as pd
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from pdbfixer import PDBFixer
import mdtraj as md
from sklearn.decomposition import PCA
import umap
from rdkit import Chem
from openff.toolkit.topology import Molecule
from openmmforcefields.generators import SMIRNOFFTemplateGenerator

def parse_first_model_atoms(path):
    """Return list of atom lines (ATOM/HETATM) from first model only."""
    atoms = []
    with open(path) as f:
        for line in f:
            stripped = line.rstrip("\n")
            if stripped.startswith("ATOM") or stripped.startswith("HETATM"):
                atoms.append(stripped)
            elif stripped.startswith("ENDMDL"):
                break
    return atoms

def rename_unique_atoms(lines, resname="LIG"):
    """Assign unique atom names (C1, C2, O1, H1...), fix residue name."""
    out = []
    element_count = {}
    for line in lines:
        element = line[76:78].strip()
        if not element:
            nm = line[12:16].strip()
            element = re.sub(r"[^A-Za-z]", "", nm)[:1].upper() or "X"
        element_count[element] = element_count.get(element, 0) + 1
        new_name = f"{element}{element_count[element]}"
        padded = new_name.ljust(4)[:4]
        if len(new_name) < 4:
            padded = " " + new_name.ljust(3)
        line = line[:12] + padded + line[16:]
        line = line[:17] + resname.rjust(3) + line[20:]
        out.append(line)
    return out

def write_ligand_pdb(atoms, out_path, resname="LIG"):
    """Write ligand atoms with unique names to PDB file."""
    renamed = rename_unique_atoms(atoms, resname)
    with open(out_path, "w") as f:
        for l in renamed:
            f.write(l + "\n")
        f.write("END\n")

def run_md(label, protein_pdb, ligand_pdb=None, n_steps=50, report_interval=10):
    print(f"\n==================== STARTING: {label} ====================", flush=True)
    has_lig = (ligand_pdb is not None)

    # Fix protein structure
    print(f"[{label}] Loading and repairing protein...", flush=True)
    fixer = PDBFixer(filename=protein_pdb)
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    with open(f"{label}_rec.pdb", "w") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f)

    pdb = app.PDBFile(f"{label}_rec.pdb")
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.topology.setUnitCellDimensions(None)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")

    if has_lig:
        # Extract ligand atoms from first model and write clean PDB
        print(f"[{label}] Preparing ligand...", flush=True)
        lig_atoms = parse_first_model_atoms(ligand_pdb)
        if not lig_atoms:
            raise RuntimeError(f"No ligand atoms found in {ligand_pdb}")
        lig_file = f"{label}_lig.pdb"
        write_ligand_pdb(lig_atoms, lig_file)

        # Load ligand with RDKit, generate GAFF template
        rdmol = Chem.AddHs(Chem.MolFromPDBFile(lig_file, removeHs=False), addCoords=True)
        offmol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
        offmol.assign_partial_charges(partial_charge_method="mmff94")
        ff.registerTemplateGenerator(SMIRNOFFTemplateGenerator(molecules=[offmol], forcefield='openff-2.1.0.offxml').generator)

        # Add ligand to modeller using OpenFF topology (ensures template match)
        lig_top = offmol.to_topology().to_openmm()
        # Get positions from RDKit molecule (angstrom) and convert to nm
        pos_ang = rdmol.GetConformer().GetPositions()  # shape (n_atoms, 3) in angstrom
        positions = [mm.Vec3(*row) * unit.angstroms for row in pos_ang]  # Vec3 with angstrom units
        positions = [pos.value_in_unit(unit.nanometers) * unit.nanometers for pos in positions]
        modeller.add(lig_top, positions)

    # Solvate
    print(f"[{label}] Adding solvent and ions...", flush=True)
    modeller.addSolvent(ff, model="tip3p", padding=0.25*unit.nanometers, ionicStrength=0.15*unit.molar)
    print(f"[{label}] Creating system ({modeller.topology.getNumAtoms()} atoms)...", flush=True)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME,
                             nonbondedCutoff=0.9*unit.nanometers, constraints=app.HBonds, hydrogenMass=1.5*unit.amu)
    system.addForce(mm.MonteCarloBarostat(1.0*unit.bar, 310.15*unit.kelvin))

    integrator = mm.LangevinMiddleIntegrator(310.15*unit.kelvin, 1.0/unit.picosecond, 0.004*unit.picoseconds)
    sim = app.Simulation(modeller.topology, system, integrator)
    sim.context.setPositions(modeller.positions)
    print(f"[{label}] Minimizing energy...", flush=True)
    sim.minimizeEnergy(maxIterations=5)
    sim.context.setVelocitiesToTemperature(310.15*unit.kelvin)
    print(f"[{label}] Running initial equilibration...", flush=True)
    sim.step(10)

    top_out = f"{label}_top.pdb"
    dcd_out = f"{label}.dcd"
    with open(top_out, "w") as f:
        app.PDBFile.writeFile(sim.topology, sim.context.getState(getPositions=True).getPositions(), f)

    sim.reporters.append(app.DCDReporter(dcd_out, report_interval))
    sim.reporters.append(app.StateDataReporter(sys.stdout, report_interval, step=True, potentialEnergy=True, temperature=True, speed=True))
    print(f"[{label}] Running {n_steps} production steps...", flush=True)
    sim.step(n_steps)

    traj = md.load(dcd_out, top=top_out)
    traj_prot = traj.atom_slice(traj.topology.select("protein and name CA"))
    traj_prot.superpose(traj_prot, 0)

    time_ns = np.arange(len(traj_prot)) * 0.0002
    pd.DataFrame({
        "System": label,
        "Time_ns": time_ns,
        "Backbone_RMSD_Angstrom": md.rmsd(traj_prot, traj_prot, 0) * 10,
        "Radius_of_Gyration_Angstrom": md.compute_rg(traj_prot) * 10
    }).to_csv(f"{label}_RMSD_Rg.csv", index=False)

    pd.DataFrame({
        "System": label,
        "Residue_Number": [a.residue.resSeq for a in traj_prot.topology.atoms],
        "CA_RMSF_Angstrom": md.rmsf(traj_prot, traj_prot, 0) * 10
    }).to_csv(f"{label}_RMSF.csv", index=False)

    xyz = traj_prot.xyz.reshape(traj_prot.n_frames, -1)
    pcs = PCA(n_components=3).fit_transform(xyz)
    umap_emb = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(xyz)
    pd.DataFrame({
        "System": label, "Time_ns": time_ns,
        "PC1": pcs[:,0], "PC2": pcs[:,1], "PC3": pcs[:,2],
        "UMAP1": umap_emb[:,0], "UMAP2": umap_emb[:,1]
    }).to_csv(f"{label}_PCA_UMAP.csv", index=False)

    disp = traj_prot.xyz - traj_prot.xyz.mean(axis=0)
    cov = np.einsum("fia,fja->ij", disp, disp) / traj_prot.n_frames
    dccm = cov / np.outer(np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov)))
    np.savetxt(f"{label}_DCCM.csv", dccm, delimiter=",")
    print(f"DONE: {label}")

if __name__ == "__main__":
    protein = "clean_2x0v.pdb"
    systems = {
        "1_GammaSitosterol_Complex": ("lig1_clean.pdb", True),
        "2_EthylLinolenate_Complex": ("lig2_clean.pdb", True),
        "3_Apo_Control_2X0V":        (None, False),
    }

    for label, (lig_pdb, has_lig) in systems.items():
        if os.path.exists(f"{label}_DCCM.csv"):
            print(f"SKIPPING (Already done): {label}")
            continue
        try:
            if has_lig:
                run_md(label, protein, lig_pdb)
            else:
                run_md(label, protein, None)
        except Exception as e:
            print(f"ERROR in {label}: {e}")
            traceback.print_exc()
            sys.stdout.flush()
            continue