"""Load, validate and assemble dye/linker templates."""

import re
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from pyedna.config import (
    DEFAULT_DNA_FORCEFIELD,
    amber_data_path,
    amber_environment,
    amber_executable,
    get_config,
    normalize_dna_forcefield,
)

try:
    import tomllib
except ImportError:
    import tomli as tomllib


_VDW_RADII = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "P": 1.80,
    "S": 1.80,
    "F": 1.47,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}


@dataclass(frozen=True)
class ClashResult:
    """Steric overlap summary for one intermolecular/contact scan."""

    score: float
    valid: bool
    min_distance: float
    atom_i: object = None
    atom_j: object = None
    threshold: float = 0.0
    hard_threshold: float = 0.0
    rejected: int = 0


def _read_attach(path):
    """Read attachment labels and atom names from an .attach file."""
    data = {}

    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}: invalid attachment line: {line}")

        label, atom = fields
        data.setdefault(label, []).append(atom)

    return data


def _mol2_resname(path):
    """Return the unique residue name stored in a MOL2 template."""
    u = _load_mol2(path)
    names = set(u.atoms.resnames)

    if len(names) != 1:
        raise ValueError(
            f"{path}: expected exactly one residue name, found {sorted(names)}"
        )

    return next(iter(names))


def _mol2_frcmod(path):
    """Return corresponding frcmod file."""
    frcmod = Path(path).with_suffix(".frcmod")

    if not frcmod.exists():
        raise FileNotFoundError(f"Missing frcmod parameter file: {frcmod}")

    return frcmod


def forcefield_id(forcefield):
    """Return the library-directory identifier for an Amber forcefield."""
    return normalize_dna_forcefield(forcefield)


def tleap_source(forcefield, family):
    """Return the tleap source file for a compact forcefield identifier."""
    value = str(forcefield).strip()
    if family == "dna":
        return f"leaprc.DNA.{normalize_dna_forcefield(value)}"
    if value.startswith("leaprc."):
        return value
    if family == "water":
        return f"leaprc.water.{value}"
    return f"leaprc.{value}"


def dye_library_leap(dye_mol2):
    """Text of the optional <dye>.leap file next to the dye MOL2 (e.g. addAtomTypes), else ''."""
    leap = Path(dye_mol2).with_suffix(".leap")
    return leap.read_text() if leap.exists() else ""


def dye_library_extra_args(dye_mol2):
    """parmchk2 arguments for an optional <dye>.atc atom-type correspondence file."""
    atc = Path(dye_mol2).with_suffix(".atc")
    return ["-atc", str(atc.resolve())] if atc.exists() else []


def _atc_atom_types(atc_path):
    """Return custom atom types declared via PARM lines in an .atc file."""
    types = set()
    for line in Path(atc_path).read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if parts[0].upper() == "PARM" and len(parts) >= 2:
            types.add(parts[1])
    return types


def _mol2_atom_types(path):
    """Return atom-name -> atom-type mapping from a MOL2 file."""
    mapping = {}
    in_atoms = False
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("@<TRIPOS>"):
            in_atoms = stripped == "@<TRIPOS>ATOM"
            continue
        if in_atoms and stripped:
            parts = stripped.split()
            if len(parts) >= 6:
                mapping[parts[1]] = parts[5]
    return mapping


def _mol2_atoms_and_bonds(path):
    """Return (atoms_by_id, bonds_by_id) from a MOL2 file."""
    atoms = {}
    bonds = {}
    section = None
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("@<TRIPOS>"):
            section = stripped
            continue
        if not stripped:
            continue
        parts = stripped.split()
        if section == "@<TRIPOS>ATOM" and len(parts) >= 6:
            atom_id = int(parts[0])
            atoms[atom_id] = (parts[1], parts[5])
            bonds.setdefault(atom_id, [])
        elif section == "@<TRIPOS>BOND" and len(parts) >= 3:
            a1, a2 = int(parts[1]), int(parts[2])
            bonds.setdefault(a1, []).append(a2)
            bonds.setdefault(a2, []).append(a1)
    return atoms, bonds


def _load_linker_type_rules(dye_mol2):
    """Load optional <dye>.linker_types.toml next to dye_mol2, or return None."""
    rules_path = Path(dye_mol2).with_suffix(".linker_types.toml")
    if not rules_path.exists():
        return None
    with rules_path.open("rb") as handle:
        data = tomllib.load(handle)

    try:
        connect_atom = data["connect_atom"]
        atom_from = str(connect_atom["from_type"]).strip()
        atom_to = str(connect_atom["to_type"]).strip()
    except KeyError as exc:
        raise ValueError(
            f"{rules_path}: missing [connect_atom] field {exc}"
        ) from exc

    h_section = data.get("connect_hydrogens")
    if h_section is not None:
        try:
            h_from = str(h_section["from_type"]).strip()
            h_to = str(h_section["to_type"]).strip()
        except KeyError as exc:
            raise ValueError(
                f"{rules_path}: missing [connect_hydrogens] field {exc}"
            ) from exc
    else:
        h_from = h_to = None

    atc_path = Path(dye_mol2).with_suffix(".atc")
    atc_types = _atc_atom_types(atc_path) if atc_path.exists() else set()
    for target in (atom_to, h_to):
        if target and not _element_from_gaff(target) and target not in atc_types:
            raise ValueError(
                f"{rules_path}: target atom type {target!r} is neither a GAFF2 type "
                f"nor declared in {atc_path.name}"
            )

    return {
        "path": rules_path,
        "atom_from": atom_from,
        "atom_to": atom_to,
        "h_from": h_from,
        "h_to": h_to,
    }


def _compute_linker_type_overrides(
    dye,
    linker,
    dye_mol2,
    linker3_mol2,
    linker5_mol2,
    linker3_5connect,
    linker5_3connect,
):
    """Validate dye-linker atom-type compatibility and return per-atom retyping overrides.

    Returns a tuple of (resname, original_resid, atom_name, new_type) entries
    (original_resid=1 for linker5, 3 for linker3).
    """
    rules = _load_linker_type_rules(dye_mol2)
    atc_path = Path(dye_mol2).with_suffix(".atc")

    if rules is not None:
        overrides = []
        for mol2_path, orig_resid, connect_name in (
            (linker5_mol2, 1, linker5_3connect),
            (linker3_mol2, 3, linker3_5connect),
        ):
            resname = _mol2_resname(mol2_path)
            atoms, bonds = _mol2_atoms_and_bonds(mol2_path)
            matches = [aid for aid, (name, _) in atoms.items() if name == connect_name]
            if len(matches) != 1:
                raise ValueError(
                    f"{mol2_path}: expected one connecting atom {connect_name!r}, "
                    f"found {len(matches)}"
                )
            cid = matches[0]
            _, ctype = atoms[cid]
            if ctype != rules["atom_from"]:
                raise ValueError(
                    f"Dye {dye!r} ({rules['path'].name}) expects linker {linker!r} "
                    f"connecting atom {connect_name!r} in {mol2_path.name} to have "
                    f"atom type {rules['atom_from']!r}, found {ctype!r}."
                )
            overrides.append((resname, orig_resid, connect_name, rules["atom_to"]))

            if rules["h_from"] is not None:
                bonded_h = []
                for nid in bonds.get(cid, ()):
                    n_name, n_type = atoms[nid]
                    elem = _element_from_gaff(n_type) or _element_from_name(n_name)
                    if elem == "H":
                        bonded_h.append((n_name, n_type))
                if not bonded_h:
                    raise ValueError(
                        f"Dye {dye!r} ({rules['path'].name}) expects linker {linker!r} "
                        f"connecting atom {connect_name!r} in {mol2_path.name} to have "
                        f"bonded {rules['h_from']!r} hydrogens, found none."
                    )
                bad_h = [
                    (n_name, n_type)
                    for n_name, n_type in bonded_h
                    if n_type != rules["h_from"]
                ]
                if bad_h:
                    raise ValueError(
                        f"Dye {dye!r} ({rules['path'].name}) expects hydrogens on "
                        f"linker {linker!r} atom {connect_name!r} in {mol2_path.name} "
                        f"to have atom type {rules['h_from']!r}, found {bad_h}."
                    )
                for h_name, _ in bonded_h:
                    overrides.append((resname, orig_resid, h_name, rules["h_to"]))
        return tuple(overrides)

    l3_type = _mol2_atom_types(linker3_mol2).get(linker3_5connect)
    l5_type = _mol2_atom_types(linker5_mol2).get(linker5_3connect)

    if not atc_path.exists():
        custom_linker_types = sorted(
            {t for t in (l3_type, l5_type) if t and not _element_from_gaff(t)}
        )
        if custom_linker_types:
            raise ValueError(
                f"Linker {linker!r} uses custom non-GAFF atom type(s) "
                f"{', '.join(repr(t) for t in custom_linker_types)}, which are not "
                f"defined by stock dye {dye!r}. Pair {dye!r} with a standard GAFF2 "
                f"linker (e.g. 'C3', 'C6', 'DE')."
            )
        return ()

    atc_types = _atc_atom_types(atc_path)
    if not atc_types:
        return ()

    bad_types = sorted({t for t in (l3_type, l5_type) if t not in atc_types})
    if bad_types:
        raise ValueError(
            f"Refitted dye {dye!r} uses custom atom types defined in {atc_path.name} "
            f"({', '.join(sorted(atc_types))}), but linker {linker!r} connects via "
            f"atom type(s) {', '.join(repr(t) for t in bad_types)} and no "
            f"{Path(dye_mol2).with_suffix('.linker_types.toml').name} retyping rule exists."
        )
    return ()


def resolve_connect_frcmod(lnk_root, linker_forcefield, dna_forcefield):
    """Return shared DNA-linker compatibility parameters for a forcefield pair."""
    connect_dir = Path(lnk_root) / "connect" / linker_forcefield / dna_forcefield
    canonical = connect_dir / "connectparams.frcmod"
    legacy = connect_dir / "connectparms.frcmod"

    if canonical.exists():
        return canonical
    if legacy.exists():
        return legacy

    raise FileNotFoundError(
        "Missing DNA-linker compatibility parameters.\n\n"
        "The requested structure requires:\n"
        f"linker forcefield: {linker_forcefield}\n"
        f"DNA forcefield: {dna_forcefield}\n\n"
        f"Expected compatibility file:\n{canonical}\n\n"
        "This file contains manually curated Amber parameters connecting "
        f"DNA {dna_forcefield} residues with {linker_forcefield} linker residues.\n\n"
        "Please add the required bond/angle/dihedral terms manually to this "
        "connectparams.frcmod file before proceeding."
    )


def _element_from_gaff(atom_type):
    """Infer chemical element from an Amber/GAFF atom type."""
    atom_type = str(atom_type).strip().lower()
    if not atom_type:
        return ""

    if atom_type.startswith("cl"):
        return "Cl"
    if atom_type.startswith("br"):
        return "Br"
    if atom_type.startswith("si"):
        return "Si"
    if atom_type.startswith("se"):
        return "Se"

    return {
        "c": "C",
        "h": "H",
        "n": "N",
        "o": "O",
        "p": "P",
        "s": "S",
        "f": "F",
        "i": "I",
    }.get(atom_type[0], "")


def _element_from_name(atom_name):
    """Infer chemical element from leading letters of an atom name (fallback for custom types)."""
    match = re.match(r"^[A-Za-z]+", str(atom_name).strip())
    if not match:
        return ""
    letters = match.group(0)
    if len(letters) >= 2:
        two = letters[:2].capitalize()
        if two in {"Cl", "Br", "Si", "Se"}:
            return two
    one = letters[0].upper()
    return one if one in {"C", "H", "N", "O", "P", "S", "F", "I", "B"} else ""


def _load_mol2(path):
    """Load a MOL2 template and normalize element metadata."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown elements found for some atoms.*")
        warnings.filterwarnings("ignore", message="Failed to guess the mass.*")
        u = mda.Universe(str(path))

    elements = [
        _element_from_gaff(atom_type) or _element_from_name(name)
        for atom_type, name in zip(u.atoms.types, u.atoms.names)
    ]
    u.add_TopologyAttr("elements", elements)

    return u


def _mol2_atom_names(path):
    """Return atom names defined in a MOL2 file."""
    return set(_load_mol2(path).atoms.names)


def _validate_attach(mol2, attach, expected):
    """Validate attachment labels and referenced MOL2 atoms."""
    data = _read_attach(attach)

    if set(data) != set(expected):
        raise ValueError(
            f"{attach}: expected attachment labels {sorted(expected)}, "
            f"found {sorted(data)}"
        )

    for label, count in expected.items():
        if len(data[label]) != count:
            raise ValueError(
                f"{attach}: expected {count} {label} entry/entries, "
                f"found {len(data[label])}"
            )

    names = _mol2_atom_names(mol2)
    missing = [
        atom
        for atoms in data.values()
        for atom in atoms
        if atom not in names
    ]

    if missing:
        raise ValueError(
            f"{attach}: attachment atoms not found in {mol2}: {missing}"
        )

    return data


def _atom(universe, name):
    """Return one uniquely named atom."""
    atoms = universe.select_atoms(f"name {name}")

    if len(atoms) != 1:
        raise ValueError(
            f"{universe.filename}: expected one atom named {name}, "
            f"found {len(atoms)}"
        )

    return atoms[0]


def _unit(vector):
    """Return normalized vector."""
    norm = np.linalg.norm(vector)

    if norm < 1e-10:
        raise ValueError("Cannot normalize zero-length vector")

    return vector / norm


def _attachment_direction(universe, atom_name, coords=None):
    """Estimate outward direction from an attachment atom and its neighbors."""
    atom = _atom(universe, atom_name)
    coords = universe.atoms.positions if coords is None else coords
    neighbors = atom.bonded_atoms.indices

    if len(neighbors) == 0:
        raise ValueError(f"Attachment atom {atom.name} has no bonded neighbors")

    return _unit(coords[atom.index] - coords[neighbors].mean(axis=0))


def _rotate_about_axis(coords, origin, axis, angle_deg):
    """Rotate coordinates around an arbitrary axis."""
    rotation = Rotation.from_rotvec(np.deg2rad(angle_deg) * _unit(axis))
    return rotation.apply(coords - origin) + origin


def _element(atom):
    """Return a normalized element symbol for an MDAnalysis atom."""
    element = (
        getattr(atom, "element", "")
        or _element_from_gaff(atom.type)
        or _element_from_name(atom.name)
    )
    if not element:
        raise ValueError(f"Cannot determine element for atom {atom.name}")
    return element[0].upper() + element[1:].lower()


def _atom_label(atom):
    """Return a concise atom identifier for diagnostics."""
    return (
        f"{getattr(atom, 'resname', '?')}:{getattr(atom, 'resid', '?')}:"
        f"{atom.name}(id={getattr(atom, 'id', atom.index + 1)})"
    )


def _vdw_radii(atoms):
    """Return van der Waals radii for atoms used in steric screening."""
    radii = []

    for atom in atoms:
        element = _element(atom)
        try:
            radii.append(_VDW_RADII[element])
        except KeyError as exc:
            raise ValueError(
                f"No van der Waals radius configured for element {element!r} "
                f"on atom {_atom_label(atom)}"
            ) from exc

    return np.asarray(radii, dtype=float)


def _clash_result(
    moving,
    fixed,
    moving_coords=None,
    fixed_coords=None,
    exclude_pairs=(),
    soft_scale=0.75,
    hard_scale=0.50,
):
    """Return all-atom, element-aware intermolecular steric diagnostics."""
    moving_coords = (
        moving.positions if moving_coords is None else np.asarray(moving_coords)
    )
    fixed_coords = (
        fixed.positions if fixed_coords is None else np.asarray(fixed_coords)
    )

    distances = cdist(moving_coords, fixed_coords)
    radius_sums = _vdw_radii(moving)[:, None] + _vdw_radii(fixed)[None, :]
    soft_thresholds = soft_scale * radius_sums
    hard_thresholds = hard_scale * radius_sums
    mask = np.ones(distances.shape, dtype=bool)

    for moving_idx, fixed_idx in exclude_pairs:
        mask[moving_idx, fixed_idx] = False

    if not np.any(mask):
        return ClashResult(score=0.0, valid=True, min_distance=np.inf)

    overlap = np.clip(soft_thresholds - distances, 0.0, None)
    score = float(np.sum((overlap[mask]) ** 2))

    masked_distances = np.where(mask, distances, np.inf)
    min_flat = int(np.argmin(masked_distances))
    min_i, min_j = np.unravel_index(min_flat, distances.shape)

    hard_clashes = mask & (distances < hard_thresholds)
    valid = not np.any(hard_clashes)

    return ClashResult(
        score=score,
        valid=valid,
        min_distance=float(distances[min_i, min_j]),
        atom_i=moving[min_i],
        atom_j=fixed[min_j],
        threshold=float(soft_thresholds[min_i, min_j]),
        hard_threshold=float(hard_thresholds[min_i, min_j]),
    )


def _clash_score(moving, fixed, moving_coords=None, fixed_coords=None,
                 exclude_pair=None):
    """Return all-atom intermolecular steric overlap penalty."""
    exclude_pairs = () if exclude_pair is None else (exclude_pair,)
    return _clash_result(
        moving,
        fixed,
        moving_coords=moving_coords,
        fixed_coords=fixed_coords,
        exclude_pairs=exclude_pairs,
    ).score


def _format_clash(result):
    """Return a compact human-readable clash diagnostic."""
    if result.atom_i is None or result.atom_j is None:
        return "no atom pair available"
    return (
        f"{_atom_label(result.atom_i)} -- {_atom_label(result.atom_j)}\n"
        f"  distance: {result.min_distance:.3f} A\n"
        f"  hard minimum: {result.hard_threshold:.3f} A\n"
        f"  clash score: {result.score:.3f}"
    )


def _generate_linker_conformers(linker, n_conformers=20, seed=7):
    """
    Generate linker conformers using RDKit.

    RDKit is only used for geometry generation.
    The Amber/GAFF template remains the source of truth.

    Only coordinates of the original Amber atoms are returned.
    """

    rw = Chem.RWMol()

    # Store the number of Amber atoms before adding temporary H
    n_atoms = len(linker.atoms)

    # Preserve original Amber atom ordering
    for atom in linker.atoms:
        rw.AddAtom(
            Chem.Atom(atom.element)
        )

    # Preserve connectivity
    for bond in linker.bonds:
        rw.AddBond(
            int(bond.indices[0]),
            int(bond.indices[1]),
            Chem.BondType.SINGLE,
        )

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)

    # Add temporary hydrogens for MMFF
    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.5

    conf_ids = AllChem.EmbedMultipleConfs(
        mol_h,
        numConfs=n_conformers,
        params=params,
    )

    if not conf_ids:
        raise RuntimeError(
            "RDKit failed to generate linker conformers"
        )

    try:
        energies = AllChem.MMFFOptimizeMoleculeConfs(
            mol_h,
            maxIters=200,
        )
    except Exception:
        energies = [(0, 0)] * len(conf_ids)

    conformers = []

    for conf_id, (_, energy) in zip(conf_ids, energies):

        conf = mol_h.GetConformer(conf_id)

        # Only keep coordinates belonging to original Amber atoms.
        # RDKit appends added hydrogens after these atoms.
        coords = np.array(
            [
                [
                    conf.GetAtomPosition(i).x,
                    conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z,
                ]
                for i in range(n_atoms)
            ]
        )

        if coords.shape != (n_atoms, 3):
            raise RuntimeError(
                "RDKit coordinate mapping failed"
            )

        conformers.append(
            (
                coords,
                float(energy),
            )
        )

    return conformers


def _place_conformer(linker, coords, linker_atom_name, dye, dye_atom_name,
                     fixed, bond_length=1.50, angle_step=10.0):
    """Place one linker conformer and find its best axial orientation."""
    linker_atom = _atom(linker, linker_atom_name)
    dye_atom = _atom(dye, dye_atom_name)

    linker_idx = linker_atom.index
    dye_idx = dye_atom.index

    dye_direction = _attachment_direction(dye, dye_atom_name)
    linker_direction = _attachment_direction(
        linker, linker_atom_name, coords=coords
    )

    # Outward directions must oppose one another across the new bond.
    rotation, _ = Rotation.align_vectors(
        np.array([-dye_direction]),
        np.array([linker_direction]),
    )

    placed = rotation.apply(coords - coords[linker_idx])

    target = dye_atom.position + bond_length * dye_direction
    placed += target

    best_coords = None
    best_result = None
    best_invalid = None
    rejected = 0

    for angle in np.arange(0.0, 360.0, angle_step):
        candidate = _rotate_about_axis(
            placed,
            target,
            dye_direction,
            angle,
        )

        result = _clash_result(
            linker.atoms,
            fixed,
            moving_coords=candidate,
            exclude_pairs=((linker_idx, dye_idx),),
        )

        if not result.valid:
            rejected += 1
            if (
                best_invalid is None
                or result.min_distance > best_invalid.min_distance
            ):
                best_invalid = result
            continue

        if best_result is None or result.score < best_result.score:
            best_result = result
            best_coords = candidate.copy()

    if best_result is None:
        return None, best_invalid, rejected

    best_result = ClashResult(
        score=best_result.score,
        valid=True,
        min_distance=best_result.min_distance,
        atom_i=best_result.atom_i,
        atom_j=best_result.atom_j,
        threshold=best_result.threshold,
        hard_threshold=best_result.hard_threshold,
        rejected=rejected,
    )
    return best_coords, best_result, rejected


def _select_linker_pair(
    dye,
    linker3,
    linker5,
    dye3_atom,
    dye5_atom,
    linker3_atom,
    linker5_atom,
    n_conformers=20,
    bond_length=1.50,
    angle_step=10.0,
    label="dye-linker",
):
    """Select the globally lowest-clash DE3/DE5 conformer combination."""
    conformers3 = _generate_linker_conformers(
        linker3,
        n_conformers=n_conformers,
        seed=7,
    )
    conformers5 = _generate_linker_conformers(
        linker5,
        n_conformers=n_conformers,
        seed=17,
    )

    best = None
    best_key = (np.inf, np.inf)
    rejected3 = 0
    rejected5 = 0
    best_invalid = None

    for coords3, energy3 in conformers3:
        placed3, result3, n_rejected3 = _place_conformer(
            linker3,
            coords3,
            linker3_atom,
            dye,
            dye3_atom,
            dye.atoms,
            bond_length=bond_length,
            angle_step=angle_step,
        )
        rejected3 += n_rejected3

        if placed3 is None:
            if (
                result3 is not None
                and (best_invalid is None
                     or result3.min_distance > best_invalid.min_distance)
            ):
                best_invalid = result3
            continue

        linker3.atoms.positions = placed3

        # Dye is deliberately first so its atom indices remain unchanged.
        fixed = mda.Merge(dye.atoms, linker3.atoms)

        for coords5, energy5 in conformers5:
            placed5, result5, n_rejected5 = _place_conformer(
                linker5,
                coords5,
                linker5_atom,
                dye,
                dye5_atom,
                fixed.atoms,
                bond_length=bond_length,
                angle_step=angle_step,
            )
            rejected5 += n_rejected5

            if placed5 is None:
                if (
                    result5 is not None
                    and (best_invalid is None
                         or result5.min_distance > best_invalid.min_distance)
                ):
                    best_invalid = result5
                continue

            # result5 contains both:
            #   DE5 <-> dye
            #   DE5 <-> DE3
            # while result3 contains DE3 <-> dye.
            total_clash = result3.score + result5.score
            total_energy = energy3 + energy5

            # Sterics dominate. Conformer MMFF/UFF energy only breaks ties.
            key = (total_clash, total_energy)

            if key < best_key:
                best_key = key
                best = (placed3.copy(), placed5.copy())

    if best is None:
        detail = _format_clash(best_invalid) if best_invalid else "none"
        raise RuntimeError(
            f"Could not generate a clash-free {label} assembly.\n\n"
            f"Sampled:\n"
            f"  linker3 conformers: {len(conformers3)}\n"
            f"  linker5 conformers: {len(conformers5)}\n"
            f"  rejected linker3 rotations: {rejected3}\n"
            f"  rejected linker5 rotations: {rejected5}\n\n"
            f"Closest contact in best attempted geometry:\n  {detail}"
        )

    linker3.atoms.positions = best[0]
    linker5.atoms.positions = best[1]

    return linker3, linker5


def _topological_exclusion_mask(universe):
    """Return pairs excluded from final nonbonded steric validation."""
    atoms = universe.atoms
    excluded = np.eye(len(atoms), dtype=bool)
    adjacency = [set() for _ in atoms]

    for bond in universe.bonds:
        i, j = map(int, bond.atoms.indices)
        excluded[i, j] = True
        excluded[j, i] = True
        adjacency[i].add(j)
        adjacency[j].add(i)

    # 1-3 pairs are angle terms, not ordinary nonbonded contacts.
    for i, neighbors in enumerate(adjacency):
        for j in neighbors:
            for k in adjacency[j]:
                if k != i:
                    excluded[i, k] = True
                    excluded[k, i] = True

    return excluded


def validate_mol2_geometry(mol2_file, hard_scale=0.50):
    """Fail if a MOL2 contains severe nonbonded steric overlaps."""
    mol2_file = Path(mol2_file)
    universe = _load_mol2(mol2_file)
    atoms = universe.atoms

    if len(atoms) < 2:
        return ClashResult(score=0.0, valid=True, min_distance=np.inf)

    distances = cdist(atoms.positions, atoms.positions)
    radius_sums = _vdw_radii(atoms)[:, None] + _vdw_radii(atoms)[None, :]
    hard_thresholds = hard_scale * radius_sums

    mask = np.triu(np.ones(distances.shape, dtype=bool), k=1)
    mask &= ~_topological_exclusion_mask(universe)

    if not np.any(mask):
        return ClashResult(score=0.0, valid=True, min_distance=np.inf)

    masked_distances = np.where(mask, distances, np.inf)
    min_flat = int(np.argmin(masked_distances))
    min_i, min_j = np.unravel_index(min_flat, distances.shape)

    hard_clashes = mask & (distances < hard_thresholds)
    if not np.any(hard_clashes):
        return ClashResult(
            score=0.0,
            valid=True,
            min_distance=float(distances[min_i, min_j]),
            atom_i=atoms[min_i],
            atom_j=atoms[min_j],
            hard_threshold=float(hard_thresholds[min_i, min_j]),
        )

    margins = np.where(hard_clashes, distances - hard_thresholds, np.inf)
    worst_flat = int(np.argmin(margins))
    worst_i, worst_j = np.unravel_index(worst_flat, distances.shape)
    result = ClashResult(
        score=float(np.sum((hard_thresholds[hard_clashes]
                            - distances[hard_clashes]) ** 2)),
        valid=False,
        min_distance=float(distances[worst_i, worst_j]),
        atom_i=atoms[worst_i],
        atom_j=atoms[worst_j],
        hard_threshold=float(hard_thresholds[worst_i, worst_j]),
    )

    raise RuntimeError(
        f"Linked dye-linker MOL2 failed geometry validation: {mol2_file}\n\n"
        "Severe nonbonded steric overlap detected before parmchk2/ACPYPE.\n"
        f"{_format_clash(result)}"
    )


def _write_combined_pdb(dye, linker3, linker5, output_file):
    """Write assembled structure in the PDB format expected by tleap."""
    output_file = Path(output_file)

    # Molecular order in the finished construct:
    # 5' linker -> dye -> 3' linker
    components = [
        (linker5, 1),
        (dye, 2),
        (linker3, 3),
    ]

    lines = []
    serial = 1

    for universe, resid in components:
        atoms = universe.atoms
        resname = atoms.residues[0].resname

        for atom in atoms:
            x, y, z = atom.position
            element = (
                atom.element
                if atom.element
                else (_element_from_gaff(atom.type) or _element_from_name(atom.name))
            )

            lines.append(
                f"HETATM{serial:5d} {atom.name:>4s} "
                f"{resname:>3s} B{resid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"  1.00  0.00          {element:>2s}  "
            )

            serial += 1

    lines.extend(["TER", "END"])
    output_file.write_text("\n".join(lines) + "\n")

    return output_file


@dataclass(frozen=True)
class DyeLinkerConfig:
    dye: str
    linker: str
    dye_forcefield: str
    dna_forcefield: str

    dye_mol2: Path
    linker3_mol2: Path
    linker5_mol2: Path
    linker_connect_frcmod: Path

    dye_attach: Path
    linker3_attach: Path
    linker5_attach: Path

    dye_linker_atoms: tuple[str, str]

    linker3_3connect: str
    linker3_5connect: str

    linker5_3connect: str
    linker5_5connect: str

    linker_type_overrides: tuple[tuple[str, int, str, str], ...] = ()

    @classmethod
    def from_file(cls, path):
        """Load dye/linker templates and final MOL2 attachment atoms."""
        path = Path(path)

        with path.open("rb") as handle:
            config = tomllib.load(handle)

        try:
            dyelnk = config["dyelnk"]
            dye = dyelnk["dye"]
            linker = dyelnk["linker"]
        except KeyError as exc:
            raise ValueError(
                f"{path}: missing configuration field {exc}"
            ) from exc

        return cls.from_names(
            dye,
            linker,
            dye_forcefield=dyelnk.get("dye_forcefield", "gaff2"),
            dna_forcefield=dyelnk.get("dna_forcefield", DEFAULT_DNA_FORCEFIELD),
        )

    @classmethod
    def from_names(
        cls,
        dye,
        linker,
        dye_forcefield="gaff2",
        dna_forcefield=DEFAULT_DNA_FORCEFIELD,
        dye_dir=None,
        lnk_dir=None,
    ):
        """Load dye/linker templates from the configured molecular libraries."""
        dye_ff = forcefield_id(dye_forcefield)
        dna_ff = forcefield_id(dna_forcefield)
        config = get_config()
        dye_root = dye_dir or config.libraries.dye_dir
        lnk_root = lnk_dir or config.libraries.linker_dir

        dye_directory = Path(dye_root) / dye
        dye_dir = dye_directory / dye_ff
        lnk_dir = Path(lnk_root) / linker / dye_ff / dna_ff

        dye_mol2 = dye_dir / f"{dye}.mol2"
        linker3_mol2 = lnk_dir / f"{linker}3.mol2"
        linker5_mol2 = lnk_dir / f"{linker}5.mol2"
        linker_connect_frcmod = resolve_connect_frcmod(lnk_root, dye_ff, dna_ff)

        dye_attach = dye_directory / f"{dye}.attach"
        linker3_attach = lnk_dir / f"{linker}3.attach"
        linker5_attach = lnk_dir / f"{linker}5.attach"

        files = (
            dye_mol2,
            linker3_mol2,
            linker5_mol2,
            linker_connect_frcmod,
            dye_attach,
            linker3_attach,
            linker5_attach,
        )

        missing = [str(file) for file in files if not file.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing dye-linker inputs:\n  " + "\n  ".join(missing)
            )

        dye_data = _validate_attach(
            dye_mol2,
            dye_attach,
            {"LINKER": 2},
        )

        linker3_data = _validate_attach(
            linker3_mol2,
            linker3_attach,
            {"3CONNECT": 1, "5CONNECT": 1},
        )

        linker5_data = _validate_attach(
            linker5_mol2,
            linker5_attach,
            {"3CONNECT": 1, "5CONNECT": 1},
        )

        linker_type_overrides = _compute_linker_type_overrides(
            dye=dye,
            linker=linker,
            dye_mol2=dye_mol2,
            linker3_mol2=linker3_mol2,
            linker5_mol2=linker5_mol2,
            linker3_5connect=linker3_data["5CONNECT"][0],
            linker5_3connect=linker5_data["3CONNECT"][0],
        )

        return cls(
            dye=dye,
            linker=linker,
            dye_forcefield=dye_ff,
            dna_forcefield=dna_ff,
            dye_mol2=dye_mol2,
            linker3_mol2=linker3_mol2,
            linker5_mol2=linker5_mol2,
            linker_connect_frcmod=linker_connect_frcmod,
            dye_attach=dye_attach,
            linker3_attach=linker3_attach,
            linker5_attach=linker5_attach,
            dye_linker_atoms=tuple(dye_data["LINKER"]),
            linker3_3connect=linker3_data["3CONNECT"][0],
            linker3_5connect=linker3_data["5CONNECT"][0],
            linker5_3connect=linker5_data["3CONNECT"][0],
            linker5_5connect=linker5_data["5CONNECT"][0],
            linker_type_overrides=linker_type_overrides,
        )

    @property
    def dye_bonds(self):
        """Return the two bonds joining linker3-dye-linker5."""
        dye3, dye5 = self.dye_linker_atoms

        return (
            (
                self.linker3_mol2,
                self.linker3_5connect,
                self.dye_mol2,
                dye3,
            ),
            (
                self.dye_mol2,
                dye5,
                self.linker5_mol2,
                self.linker5_3connect,
            ),
        )

    @property
    def exposed_connections(self):
        """Return ports retained for later DNA attachment."""
        return {
            "3CONNECT": (
                self.linker3_mol2,
                self.linker3_3connect,
            ),
            "5CONNECT": (
                self.linker5_mol2,
                self.linker5_5connect,
            ),
        }

    def structure_attachment_records(self):
        """Return DNA-facing attachment atoms from linker metadata."""
        res5 = _mol2_resname(self.linker5_mol2)
        res3 = _mol2_resname(self.linker3_mol2)

        # The 5'/3' keys here follow the legacy structure workflow convention:
        # 5' connects to the previous DNA O3', and 3' connects to the next DNA P.
        # They are not the same as the linker's XCONNECT labels.
        return {
            "5'": (res3, 3, self.linker3_3connect),
            "3'": (res5, 1, self.linker5_5connect),
        }

    def build_linked_mol2(self, workdir=".", name=None, n_conformers=20):
        """Run the existing assembly and tleap workflow for one dye-linker."""
        workdir = Path(workdir)
        default_name = f"{self.dye}_{self.linker}"
        tleap_input = workdir / (
            f"tleap_{name}.in" if name is not None else "tleap_dyelnk.in"
        )
        name = name or default_name

        assembled_pdb = self.assemble(
            workdir / f"{name}_assembled.pdb",
            n_conformers=n_conformers,
        )
        mol2_output = workdir / f"{name}_linked.mol2"

        self.write_tleap_input(
            assembled_pdb,
            output_file=tleap_input,
            mol2_output=mol2_output,
        )
        mol2_output = self.run_tleap(
            tleap_input,
            mol2_output,
            assembled_pdb=assembled_pdb,
            workdir=workdir,
        )
        self.build_linked_frcmod(mol2_output, workdir=workdir)
        return mol2_output

    def build_linked_frcmod(self, mol2_file, output_file=None, workdir=None):
        """Generate missing GAFF2 parameters for the combined dye-linker MOL2."""
        mol2_file = Path(mol2_file).resolve()
        output_file = Path(output_file or mol2_file.with_suffix(".frcmod")).resolve()
        workdir = Path(workdir or output_file.parent)

        if not mol2_file.exists():
            raise FileNotFoundError(f"Linked dye-linker MOL2 not found: {mol2_file}")

        validate_mol2_geometry(mol2_file)

        ff = self.dye_forcefield.lower()
        parmchk_ff = {"gaff": "1", "gaff2": "2"}.get(ff, self.dye_forcefield)
        parm_args = (
            ["-p", str(amber_data_path("dat", "leap", "parm", f"{ff}.dat"))]
            if ff in {"gaff", "gaff2"}
            else []
        )

        result = subprocess.run(
            [
                str(amber_executable("parmchk2")),
                "-i", str(mol2_file),
                "-f", "mol2",
                "-o", str(output_file),
                "-s", parmchk_ff,
                *parm_args,
                *dye_library_extra_args(self.dye_mol2),
            ],
            cwd=workdir,
            text=True,
            capture_output=True,
            env=amber_environment("parmchk2"),
        )

        output = result.stdout + result.stderr
        log_file = output_file.with_suffix(".parmchk2.log")
        log_file.write_text(output)

        if result.returncode != 0 or not output_file.exists():
            raise RuntimeError(
                f"parmchk2 failed. See:\n"
                f"  input: {mol2_file}\n"
                f"  log:   {log_file}"
            )

        return output_file

    def assemble(
        self,
        output_file=None,
        n_conformers=20,
        bond_length=1.50,
        angle_step=10.0,
    ):
        """Generate linker conformers, place both around dye, and write PDB."""
        dye = _load_mol2(self.dye_mol2)
        linker3 = _load_mol2(self.linker3_mol2)
        linker5 = _load_mol2(self.linker5_mol2)

        dye3_atom, dye5_atom = self.dye_linker_atoms

        linker3, linker5 = _select_linker_pair(
            dye=dye,
            linker3=linker3,
            linker5=linker5,
            dye3_atom=dye3_atom,
            dye5_atom=dye5_atom,
            linker3_atom=self.linker3_5connect,
            linker5_atom=self.linker5_3connect,
            n_conformers=n_conformers,
            bond_length=bond_length,
            angle_step=angle_step,
            label=f"{self.dye}/{self.linker} dye-linker",
        )

        output_file = Path(
            output_file
            or f"{self.dye}_{self.linker}_assembled.pdb"
        )

        return _write_combined_pdb(
            dye,
            linker3,
            linker5,
            output_file,
        )

    def write_tleap_input(
        self,
        assembled_pdb,
        output_file=None,
        mol2_output=None,
    ):
        """Write tleap input for bonding assembled dye/linker residues."""
        assembled_pdb = Path(assembled_pdb).resolve()
        output_file = Path(output_file or "tleap_dyelnk.in")
        mol2_output = Path(
            mol2_output or f"{self.dye}_{self.linker}_linked.mol2"
        )

        if not assembled_pdb.exists():
            raise FileNotFoundError(
                f"Assembled dye-linker PDB not found: {assembled_pdb}"
            )

        res3 = _mol2_resname(self.linker3_mol2)
        res5 = _mol2_resname(self.linker5_mol2)
        resd = _mol2_resname(self.dye_mol2)

        frc3 = _mol2_frcmod(self.linker3_mol2)
        frc5 = _mol2_frcmod(self.linker5_mol2)
        frcd = _mol2_frcmod(self.dye_mol2)
        frc_connect = self.linker_connect_frcmod

        dye3_atom, dye5_atom = self.dye_linker_atoms

        override_lines = "\n".join(
            f"set {resname}.1.{atom} type {atom_type}"
            for resname, _, atom, atom_type in self.linker_type_overrides
        )
        override_block = f"\n{override_lines}\n" if override_lines else ""

        # When custom linker retyping is active, beta-atom junction angles/dihedrals
        # (e.g. yk-c3-os in DE) are filled by parmchk2 in the next step, so skip
        # premature `check dyelnk` before linked.frcmod exists.
        check_line = "" if self.linker_type_overrides else "check dyelnk\n"

        text = f"""source {tleap_source(self.dye_forcefield, "small")}
{dye_library_leap(self.dye_mol2)}
loadAmberParams "{frc3}"
loadAmberParams "{frc5}"
loadAmberParams "{frcd}"
loadAmberParams "{frc_connect}"

{res3} = loadMol2 "{self.linker3_mol2}"
{res5} = loadMol2 "{self.linker5_mol2}"
{resd} = loadMol2 "{self.dye_mol2}"{override_block}

dyelnk = loadPdb "{assembled_pdb}"

bond dyelnk.1.{self.linker5_3connect} dyelnk.2.{dye5_atom}
bond dyelnk.2.{dye3_atom} dyelnk.3.{self.linker3_5connect}

{check_line}charge dyelnk

saveMol2 dyelnk "{mol2_output}" 1

quit
"""

        output_file.write_text(text)
        return output_file

    def run_tleap(
        self,
        tleap_input,
        mol2_output,
        assembled_pdb=None,
        workdir=None,
    ):
        """Run tleap, validate success, and remove temporary assembly files."""
        tleap_input = Path(tleap_input).resolve()
        mol2_output = Path(mol2_output).resolve()
        workdir = Path(workdir or tleap_input.parent)

        if not tleap_input.exists():
            raise FileNotFoundError(
                f"tleap input not found: {tleap_input}"
            )

        result = subprocess.run(
            [str(amber_executable("tleap")), "-f", str(tleap_input)],
            cwd=workdir,
            text=True,
            capture_output=True,
            env=amber_environment("tleap"),
        )

        output = result.stdout + result.stderr
        log_file = workdir / "tleap_dyelnk.log"
        log_file.write_text(output)

        leap_failed = (
            result.returncode != 0
            or "FATAL:" in output
            or "Exiting LEaP: Errors = 0" not in output
            or not mol2_output.exists()
        )

        if leap_failed:
            raise RuntimeError(
                f"tleap failed. See:\n"
                f"  input: {tleap_input}\n"
                f"  log:   {log_file}"
            )

        temporary_files = [
            tleap_input,
            log_file,
            Path(assembled_pdb) if assembled_pdb else None,
            workdir / "leap.log",
        ]

        for path in temporary_files:
            if path and path.exists():
                path.unlink()

        return mol2_output
