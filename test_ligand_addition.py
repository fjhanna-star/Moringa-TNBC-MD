import warnings
warnings.filterwarnings('ignore')
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from rdkit import Chem
from openff.toolkit.topology import Molecule
from openmmforcefields.generators import GAFFTemplateGenerator

print("Loading protein...")
pdb = app.PDBFile("clean_2x0v.pdb")
modeller = app.Modeller(pdb.topology, pdb.positions)
print(f"Protein atoms: {modeller.topology.getNumAtoms()}")

print("Loading ligand...")
rdmol = Chem.AddHs(Chem.MolFromPDBFile("lig1_clean.pdb", removeHs=False), addCoords=True)
print(f"RDKit atoms: {rdmol.GetNumAtoms()}")
offmol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
print(f"OpenFF molecule atoms: {offmol.n_atoms}")

ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
ff.registerTemplateGenerator(GAFFTemplateGenerator(molecules=[offmol], forcefield='gaff-2.11').generator)

print("Creating ligand topology...")
lig_top = offmol.to_topology().to_openmm()
print(f"Ligand topology atoms: {lig_top.getNumAtoms()}")

print("Adding ligand to modeller...")
pos_ang = rdmol.GetConformer().GetPositions()
positions = [mm.Vec3(*row) * unit.angstroms for row in pos_ang]
positions = [pos.value_in_unit(unit.nanometers) * unit.nanometers for pos in positions]
modeller.add(lig_top, positions)
print(f"Combined atoms: {modeller.topology.getNumAtoms()}")

print("Creating system (should not crash)...")
system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME,
                         nonbondedCutoff=1.0*unit.nanometers, constraints=app.HBonds)
print(f"System created with {system.getNumParticles()} particles")
print("SUCCESS: Ligand addition and system creation works!")

# Quick solvation test (optional)
print("Adding solvent...")
modeller.addSolvent(ff, model="tip3p", padding=1.0*unit.nanometers, ionicStrength=0.15*unit.molar)
print(f"After solvation atoms: {modeller.topology.getNumAtoms()}")
print("All good!")