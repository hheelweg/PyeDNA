"""Trajectory-derived molecular structure assembly."""

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

try:
    import tomllib
except ImportError:
    import tomli as tomllib

import numpy as np
from pyscf import dft, gto
from pyscf.geomopt.geometric_solver import optimize

from pyedna.analysis.runtime import detect_runtime_resources, require_gpu4pyscf
from pyedna.config import get_config


@dataclass(frozen=True)
class Fragment:
    name: str
    residue: int
    atom_indices: list


@dataclass(frozen=True)
class AttachmentSnapshot:
    residue: int
    dye: str
    amber_residue: int
    atom_names: tuple
    coordinates: np.ndarray
    molecule: object


def combine_molecules(molecules, basis="6-31g", spin=0):
    atoms = []
    for mol in molecules:
        atoms.extend(
            (mol.atom_symbol(i), mol.atom_coord(i, unit="Angstrom"))
            for i in range(mol.natm)
        )

    return gto.M(
        atom=atoms,
        basis=basis,
        charge=sum(mol.charge for mol in molecules),
        spin=spin,
        unit="Angstrom",
    )


def build_groups(config, attachment_mols, basis="6-31g"):
    groups = {}

    for group in config.get("groups", []):
        name = group["name"]
        residues = group["attachments"]

        missing = [r for r in residues if r not in attachment_mols]
        if missing:
            raise ValueError(f"Group '{name}' references undefined attachment residues: {missing}")

        groups[name] = combine_molecules(
            [attachment_mols[r] for r in residues],
            basis=basis,
        )

    return groups


def build_group_fragments(config, attachment_mols):
    fragments = {}

    for group in config.get("groups", []):
        name = group["name"]
        residues = group["attachments"]
        group_fragments = []
        start = 0

        for residue in residues:
            mol = attachment_mols[residue]
            stop = start + mol.natm
            group_fragments.append(
                Fragment(
                    name=str(residue),
                    residue=residue,
                    atom_indices=list(range(start, stop)),
                )
            )
            start = stop

        fragments[name] = group_fragments

    return fragments


def load_attachment_info(initial_residue, mapping_file="resid_mapping.json"):
    with open(mapping_file) as f:
        mapping = json.load(f)

    for item in mapping["attachments"]:
        if item["dna_residue"] == initial_residue:
            dye = item["dye"]
            return {
                "dye": dye,
                "amber_residue": item["amber_residue"],
                "attach_atoms": load_attach_atoms(dye),
            }

    raise ValueError(f"No mapping found for initial residue {initial_residue}")


def infer_dye_charge(dye):
    dye_dir = get_config().libraries.dye_dir

    path = Path(dye_dir) / dye / "gaff2" / f"{dye}.mol2"
    if not path.exists():
        raise FileNotFoundError(f"MOL2 file not found: {path}")

    charges, in_atoms = [], False
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            continue
        if line.startswith("@<TRIPOS>") and in_atoms:
            break
        if in_atoms and line.strip():
            fields = line.split()
            if len(fields) >= 9:
                charges.append(float(fields[8]))

    if not charges:
        raise ValueError(f"No atomic charges found in {path}")

    total = sum(charges)
    charge = int(round(total))
    if abs(total - charge) > 0.1:
        raise ValueError(f"{dye} MOL2 charges sum to {total:.4f}, not close to an integer")

    return charge


def load_attach_atoms(dye):
    dye_dir = get_config().libraries.dye_dir

    path = Path(dye_dir) / dye / f"{dye}.attach"
    if not path.exists():
        raise FileNotFoundError(f"Attach file not found: {path}")

    atoms = [
        line.split()[1]
        for line in path.read_text().splitlines()
        if len(line.split()) == 2 and line.split()[0].upper() == "LINKER"
    ]

    if not atoms:
        raise ValueError(f"No LINKER atoms found in {path}")

    return atoms


def load_qm_truncation(dye):
    path = Path(get_config().libraries.dye_dir) / dye / "qm_truncation.toml"
    with path.open("rb") as f:
        config = tomllib.load(f)
    fragment = config.get("fragment")
    rules = config.get("truncations")
    if not isinstance(fragment, dict) or type(fragment.get("charge")) is not int:
        raise ValueError(f"{path}: fragment.charge must be an integer")
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{path}: truncations must be a non-empty list")
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError(f"{path}: each truncation must be a table")
        names = rule.get("remove_atoms")
        if (not isinstance(names, list) or not names or
                any(not isinstance(name, str) or not name for name in names)):
            raise ValueError(f"{path}: remove_atoms must be a non-empty list of names")
        for key in ("cap_atom", "direction_atom"):
            if not isinstance(rule.get(key), str) or not rule[key]:
                raise ValueError(f"{path}: {key} must be a non-empty atom name")
        length = rule.get("bond_length")
        if isinstance(length, bool) or not isinstance(length, (int, float)) or not np.isfinite(length) or length <= 0:
            raise ValueError(f"{path}: bond_length must be positive and finite")
    return config


def truncate_qm_atoms(atoms, truncation, attachment_names):
    by_name = {}
    for atom in atoms:
        if atom.name in by_name:
            raise ValueError(f"Duplicate atom name in residue: {atom.name}")
        by_name[atom.name] = atom
    removed = set()
    cuts = set()
    caps = []
    for rule in truncation["truncations"]:
        names = rule["remove_atoms"]
        if len(set(names)) != len(names) or removed.intersection(names):
            raise ValueError("Truncation remove_atoms overlap or contain duplicates")
        removed.update(names)
    missing = removed - by_name.keys()
    if missing:
        raise ValueError(f"Truncation atoms not found in residue: {sorted(missing)}")
    if removed.intersection(attachment_names):
        raise ValueError("Truncation cannot remove an attachment atom")
    for rule in truncation["truncations"]:
        cap_name, direction_name = rule["cap_atom"], rule["direction_atom"]
        if cap_name not in by_name or cap_name in removed:
            raise ValueError(f"Truncation cap atom must be retained: {cap_name}")
        if direction_name not in rule["remove_atoms"]:
            raise ValueError(f"Truncation direction atom must be removed by its rule: {direction_name}")
        cap, direction = by_name[cap_name], by_name[direction_name]
        if not any(direction.index in [a.index for a in bond.atoms] for bond in cap.bonds):
            raise ValueError(f"Truncation atoms are not bonded: {cap_name} and {direction_name}")
        cut = frozenset((cap.index, direction.index))
        if cut in cuts:
            raise ValueError(f"Duplicate truncation bond: {cap_name} and {direction_name}")
        cuts.add(cut)
        position = np.asarray(cap.position) + rule["bond_length"] * unit(direction.position - cap.position)
        caps.append(("H", position))
    for name in removed:
        atom = by_name[name]
        for bond in atom.bonds:
            other = bond.atoms[0] if bond.atoms[1].index == atom.index else bond.atoms[1]
            if other.resid != atom.resid:
                raise ValueError(f"Removed atom {name} has an external bond")
            if other.name not in removed and frozenset((atom.index, other.index)) not in cuts:
                raise ValueError(f"Undeclared truncation bond: {other.name} and {name}")
    retained = [(atom.element, atom.position.copy()) for atom in atoms if atom.name not in removed]
    return retained, caps


def get_external_neighbor(atom):
    external = []

    for bond in atom.bonds:
        other = bond.atoms[0] if bond.atoms[1].index == atom.index else bond.atoms[1]
        if other.resid != atom.resid:
            external.append(other)

    if len(external) != 1:
        raise ValueError(
            f"Expected one external neighbor for {atom.name}, found {len(external)}"
        )

    return external[0]


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)

    if norm == 0:
        raise ValueError("Cannot normalize zero-length vector")

    return vector / norm


def build_cap(attachment, external, cap_type):
    direction = unit(np.asarray(external) - np.asarray(attachment))
    cap_type = cap_type.upper()

    if cap_type == "H":
        return [("H", np.asarray(attachment) + 1.01 * direction)]

    if cap_type != "CH3":
        raise ValueError("cap_type must be 'H' or 'CH3'")

    carbon = np.asarray(attachment) + 1.47 * direction
    axis = unit(np.asarray(attachment) - carbon)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = unit(np.cross(axis, ref))
    e2 = np.cross(axis, e1)

    hydrogens = []
    for phi in (0, 2 * np.pi / 3, 4 * np.pi / 3):
        hdir = -axis / 3 + np.sqrt(8 / 9) * (np.cos(phi) * e1 + np.sin(phi) * e2)
        hydrogens.append(("H", carbon + 1.09 * hdir))

    return [("C", carbon), *hydrogens]


def optimize_cap_geometry(mol, cap_indices, xc="b3lyp", maxsteps=25, resources=None):
    if not cap_indices:
        return mol

    first_cap = min(cap_indices)

    if cap_indices != list(range(first_cap, mol.natm)):
        raise ValueError("Cap atoms must be appended after the original dye atoms")

    resources = detect_runtime_resources() if resources is None else resources
    mf = (dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)).density_fit()
    mf.xc = xc
    if resources.has_gpu:
        require_gpu4pyscf()
        mf = mf.to_gpu()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt") as f:
        f.write(f"$freeze\nxyz 1-{first_cap}\n")
        f.flush()
        return optimize(mf, constraints=f.name, maxsteps=maxsteps)
