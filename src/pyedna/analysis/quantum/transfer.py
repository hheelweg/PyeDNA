"""Fragment-orbital transfer integrals from a joint converged Fock operator."""

import re

import numpy as np


def as_numpy(value):
    return np.asarray(value.get() if hasattr(value, "get") else value)


def parse_orbital_selector(selector):
    if not isinstance(selector, str):
        raise ValueError("Orbital selector must be HOMO, HOMO-n, LUMO, or LUMO+n")
    match = re.fullmatch(r"(HOMO(?:-([1-9][0-9]*))?|LUMO(?:\+([1-9][0-9]*))?)", selector.upper())
    if not match:
        raise ValueError(f"Invalid orbital selector: {selector}")
    return ("HOMO", int(match.group(2) or 0)) if match.group(1).startswith("HOMO") else ("LUMO", int(match.group(3) or 0))


def _orbital_index(selector, energies, occupations):
    kind, offset = parse_orbital_selector(selector)
    candidates = np.flatnonzero(np.isclose(occupations, 2 if kind == "HOMO" else 0))
    candidates = candidates[np.argsort(energies[candidates])]
    if offset >= len(candidates):
        raise ValueError(f"Orbital selector {selector} is outside the available orbital range")
    return int(candidates[-1 - offset] if kind == "HOMO" else candidates[offset])


def _real_array(value, name):
    array = as_numpy(value)
    if np.iscomplexobj(array) or not np.all(np.isfinite(array)):
        raise ValueError(f"transfer_integrals requires finite real {name}")
    return array


def _atom_basis(mol):
    slices = mol.aoslice_by_atom()
    atoms = []
    for atom, (shell_start, shell_end, ao_start, ao_end) in enumerate(slices):
        shells = []
        for shell in range(shell_start, shell_end):
            shells.append((mol.bas_angular(shell), mol.bas_kappa(shell),
                           mol.bas_exp(shell).tolist(), mol.bas_ctr_coeff(shell).tolist()))
        atoms.append({"element": mol.atom_pure_symbol(atom),
                      "coordinates": mol.atom_coord(atom, unit="Angstrom").tolist(),
                      "ao_start": int(ao_start), "ao_end": int(ao_end), "shells": shells})
    return atoms


def capture_transfer_data(dft_result, selectors, reference, fragments):
    mol, mf = dft_result.molecule, dft_result.mean_field
    if not mf.converged:
        raise ValueError("transfer_integrals requires converged SCF calculations")
    energies = _real_array(mf.mo_energy, "orbital energies")
    occupations = _real_array(mf.mo_occ, "orbital occupations")
    if (mol.spin != 0 or energies.ndim != 1 or occupations.shape != energies.shape
            or not np.all(np.isclose(occupations, 0) | np.isclose(occupations, 2))):
        raise ValueError("transfer_integrals requires a restricted closed-shell reference")
    coefficients = mf.mo_coeff
    if (len(coefficients.shape) != 2 or coefficients.shape != (mol.nao, len(energies))
            or np.issubdtype(coefficients.dtype, np.complexfloating)):
        raise ValueError("transfer_integrals requires real restricted MO coefficients")
    data = {"atoms": _atom_basis(mol), "cart": bool(mol.cart),
            "fragments": fragments, "charge": mol.charge, "orbitals": {}}
    solvent = getattr(mf, "with_solvent", None)
    data["solvent"] = None if solvent is None else {
        name: getattr(solvent, name, None)
        for name in ("method", "eps", "vdw_scale", "lebedev_order", "frozen")
    }
    if selectors:
        for selector in selectors:
            index = _orbital_index(selector, energies, occupations)
            data["orbitals"][selector] = _real_array(coefficients[:, index], "orbital coefficients")
    if reference:
        dm = mf.make_rdm1()
        data["fock"] = _real_array(mf.get_fock(None, None, None, dm), "Fock matrix")
        data["overlap"] = _real_array(mf.get_ovlp(), "overlap matrix")
    return data


def _mapped_ao_indices(fragment, reference):
    if fragment["cart"] != reference["cart"]:
        raise ValueError("Fragment and reference AO representations differ")
    by_residue = {item["residue"]: item["atom_indices"] for item in reference["fragments"]}
    if len(by_residue) != len(reference["fragments"]):
        raise ValueError("Reference attachment metadata contains duplicates")
    reference_indices = [index for item in reference["fragments"] for index in item["atom_indices"]]
    if reference_indices != list(range(len(reference["atoms"]))):
        raise ValueError("Reference attachment metadata must cover atoms in their original order")
    source_indices = [index for item in fragment["fragments"] for index in item["atom_indices"]]
    if source_indices != list(range(len(fragment["atoms"]))):
        raise ValueError("Fragment attachment metadata must cover atoms in their original order")
    mapped = []
    for item in fragment["fragments"]:
        residue = item["residue"]
        if residue not in by_residue or len(item["atom_indices"]) != len(by_residue[residue]):
            raise ValueError(f"Fragment and reference atom counts differ for attachment {residue}")
        used = set()
        for source in item["atom_indices"]:
            a = fragment["atoms"][source]
            candidates = []
            for target in by_residue[residue]:
                b = reference["atoms"][target]
                if (a["element"] == b["element"] and a["shells"] == b["shells"] and
                        a["ao_end"] - a["ao_start"] == b["ao_end"] - b["ao_start"] and
                        np.allclose(a["coordinates"], b["coordinates"], rtol=0, atol=1e-8)):
                    candidates.append(target)
            if len(candidates) != 1 or candidates[0] in used:
                raise ValueError(f"Fragment and reference geometry or AO basis differs or is ambiguous for attachment {residue}")
            target = candidates[0]
            used.add(target)
            b = reference["atoms"][target]
            mapped.extend(range(b["ao_start"], b["ao_end"]))
    if len(mapped) != sum(atom["ao_end"] - atom["ao_start"] for atom in fragment["atoms"]):
        raise ValueError("Fragment attachment metadata does not cover its AO basis")
    return mapped


def projected_transfer_integral(fock, overlap, coefficients):
    projected_fock = coefficients.T @ fock @ coefficients
    projected_overlap = coefficients.T @ overlap @ coefficients
    if (not np.all(np.isfinite(projected_fock)) or not np.all(np.isfinite(projected_overlap))
            or not np.allclose(projected_fock, projected_fock.T, rtol=1e-9, atol=1e-10)
            or not np.allclose(projected_overlap, projected_overlap.T, rtol=1e-9, atol=1e-10)):
        raise ValueError("Projected Fock and overlap matrices must be finite and symmetric")
    eigenvalues, vectors = np.linalg.eigh(projected_overlap)
    if eigenvalues[-1] <= 0 or eigenvalues[0] <= 1e-10 * eigenvalues[-1]:
        raise ValueError("Projected orbital overlap is singular or ill-conditioned")
    inv_root = (vectors / np.sqrt(eigenvalues)) @ vectors.T
    orthogonal_fock = inv_root @ projected_fock @ inv_root
    return float(projected_overlap[0, 1]), projected_fock, float(orthogonal_fock[0, 1]), projected_overlap


def evaluate_transfer(first, second, reference, pair):
    if first["charge"] + second["charge"] != reference["charge"]:
        raise ValueError("Reference charge must equal the sum of fragment charges")
    if any(fragment["solvent"] != reference["solvent"] for fragment in (first, second)):
        raise ValueError("Fragment and reference solvent settings differ")
    fock, overlap = reference["fock"], reference["overlap"]
    if fock.shape != overlap.shape or fock.ndim != 2 or fock.shape[0] != fock.shape[1]:
        raise ValueError("Reference Fock and overlap matrices have incompatible shapes")
    coeff = np.zeros((fock.shape[0], 2))
    first_residues = {item["residue"] for item in first["fragments"]}
    second_residues = {item["residue"] for item in second["fragments"]}
    reference_residues = {item["residue"] for item in reference["fragments"]}
    if first_residues & second_residues or first_residues | second_residues != reference_residues:
        raise ValueError("Fragment attachments must be disjoint and cover the reference")
    for column, (fragment, selector) in enumerate(zip((first, second), pair)):
        mapped = _mapped_ao_indices(fragment, reference)
        orbital = fragment["orbitals"][selector]
        if len(mapped) != len(orbital) or len(set(mapped)) != len(mapped):
            raise ValueError("Fragment AO mapping is incomplete or overlapping")
        coeff[mapped, column] = orbital
    return projected_transfer_integral(fock, overlap, coeff)
