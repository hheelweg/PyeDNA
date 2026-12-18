"""PySCF quantum-analysis backend."""

import subprocess

import numpy as np
from pyscf import dft, gto

from pyedna.analysis.runtime import require_gpu4pyscf
from .base import DFTResult, QuantumBackend


class PySCFBackend(QuantumBackend):
    name = "pyscf"

    def __init__(self, device="cpu"):
        if device not in ("cpu", "gpu"):
            raise ValueError("PySCF device must be 'cpu' or 'gpu'")
        self.device = device

    def run_dft(self, molecule_input, molecule_id, settings):
        mol, mf, occ, virt, orbital_energies = run_dft(
            molecule_input,
            molecule_id=molecule_id,
            device=self.device,
            **settings,
        )
        return DFTResult(
            molecule=mol,
            mean_field=mf,
            occupied_orbitals=occ,
            virtual_orbitals=virt,
            orbital_energies=orbital_energies,
        )

    def run_tddft(self, dft_result, output_flags, settings):
        return run_tddft(
            dft_result.molecule,
            dft_result.mean_field,
            dft_result.occupied_orbitals,
            dft_result.virtual_orbitals,
            output_flags,
            device=self.device,
            fragments=settings.get("fragments"),
            state_ids=settings.get("state_ids"),
            tda=settings.get("tda", True),
            singlet=settings.get("singlet", True),
        )

    def capture_transfer_data(self, dft_result, selectors, reference, fragments):
        from .transfer import capture_transfer_data

        return capture_transfer_data(dft_result, selectors, reference, fragments)


def run_dft(molecule_input, molecule_id, device="cpu", **settings):
    if device == "gpu":
        return do_dft_gpu(molecule_input, molecule_id=molecule_id, **settings)
    return do_dft_cpu(molecule_input, molecule_id=molecule_id, **settings)


def run_dft_gpu(molecule_input, molecule_id, **settings):
    return do_dft_gpu(molecule_input, molecule_id=molecule_id, **settings)


def run_tddft(
    molecule_mol,
    molecule_mf,
    occupied_orbitals,
    virtual_orbitals,
    output_flags,
    *,
    device="cpu",
    fragments=None,
    state_ids=None,
    tda=True,
    singlet=True,
):
    if device == "gpu":
        return do_tddft_gpu(
            molecule_mol,
            molecule_mf,
            occupied_orbitals,
            virtual_orbitals,
            output_flags,
            fragments=fragments,
            state_ids=[0] if state_ids is None else state_ids,
            TDA=tda,
            singlet=singlet,
        )
    return do_tddft_cpu(
        molecule_mol,
        molecule_mf,
        occupied_orbitals,
        virtual_orbitals,
        output_flags,
        fragments=fragments,
        state_ids=[0] if state_ids is None else state_ids,
        TDA=tda,
        singlet=singlet,
    )


def run_tddft_gpu(
    molecule_mol,
    molecule_mf,
    occupied_orbitals,
    virtual_orbitals,
    output_flags,
    *,
    fragments=None,
    state_ids=None,
    tda=True,
    singlet=True,
):
    return do_tddft_gpu(
        molecule_mol,
        molecule_mf,
        occupied_orbitals,
        virtual_orbitals,
        output_flags,
        fragments=fragments,
        state_ids=[0] if state_ids is None else state_ids,
        TDA=tda,
        singlet=singlet,
    )


def do_dft_gpu(
    molecule,
    molecule_id,
    basis="6-31g",
    xc="b3lyp",
    density_fit=False,
    charge=0,
    spin=0,
    scf_cycles=200,
    verbosity=4,
    optimize_cap=False,
):
    require_gpu4pyscf()
    from gpu4pyscf.dft import rks

    mol = gto.M(atom=molecule, basis=basis, charge=charge, spin=spin)
    mol.verbose = verbosity

    if optimize_cap:
        mf_opt = rks.RKS(mol, xc=xc).density_fit()
        mf_opt.verbose = 0
        freeze_atom_string = f"1-{len(molecule) - 2}"
        mol = constrained_optimization(mf_opt, molecule_id, freeze_atom_string)

    mf = rks.RKS(mol)
    mf.xc = xc
    mf.max_cycle = scf_cycles
    mf.conv_tol = 1e-6
    if density_fit:
        mf = mf.density_fit()
    mf = mf.PCM()
    mf.with_solvent.method = "COSMO"
    

    mf.kernel()

    mo = mf.mo_coeff
    occ = mo[:, mf.mo_occ != 0]
    virt = mo[:, mf.mo_occ == 0]
    orbital_energies = mf.mo_energy

    return mol, mf, occ, virt, orbital_energies


def do_dft_cpu(
    molecule,
    molecule_id,
    basis="6-31g",
    xc="b3lyp",
    density_fit=False,
    charge=0,
    spin=0,
    scf_cycles=200,
    verbosity=4,
    optimize_cap=False,
):
    mol = gto.M(atom=molecule, basis=basis, charge=charge, spin=spin)
    mol.verbose = verbosity

    if optimize_cap:
        mf_opt = dft.RKS(mol, xc=xc).density_fit()
        mf_opt.verbose = 0
        freeze_atom_string = f"1-{len(molecule) - 2}"
        mol = constrained_optimization(mf_opt, molecule_id, freeze_atom_string)

    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf.xc = xc
    mf.max_cycle = scf_cycles
    mf.conv_tol = 1e-6
    if density_fit:
        mf = mf.density_fit()
    mf = mf.PCM()
    mf.with_solvent.method = "COSMO"

    mf.kernel()

    mo = mf.mo_coeff
    if spin == 0:
        occ = mo[:, mf.mo_occ != 0]
        virt = mo[:, mf.mo_occ == 0]
    else:
        occ = tuple(coeff[:, occupations != 0] for coeff, occupations in zip(mo, mf.mo_occ))
        virt = tuple(coeff[:, occupations == 0] for coeff, occupations in zip(mo, mf.mo_occ))
    orbital_energies = mf.mo_energy

    return mol, mf, occ, virt, orbital_energies


def do_tddft_gpu(
    molecule_mol,
    molecule_mf,
    occ_orbits,
    virt_orbits,
    quantum_dict,
    fragments=None,
    state_ids=None,
    TDA=False,
    singlet=True,
):
    require_gpu4pyscf()
    import cupy as cp

    state_ids = [0] if state_ids is None else state_ids
    nstates = len(state_ids)

    if quantum_dict["OPA"]:
        _validate_opa_reference(molecule_mol, molecule_mf, fragments, TDA, singlet)
    molecule_td = molecule_mf.TDA() if TDA else molecule_mf.TDDFT()
    if quantum_dict["OPA"] and getattr(molecule_td, "singlet", None) is not True:
        raise ValueError("OPA requires a singlet TDA solver")
    molecule_td = molecule_td.run(nstates=nstates)

    exc_energies = [molecule_td.e[state_id] for state_id in state_ids]
    trans_dipoles = [molecule_td.transition_dipole()[state_id] for state_id in state_ids]
    trans_quadpoles = [molecule_td.transition_quadrupole()[state_id] for state_id in state_ids]

    osc_strengths = [
        2 / 3 * exc_energies[i] * np.linalg.norm(trans_dipoles[i]) ** 2
        for i in range(len(exc_energies))
    ]
    osc_idx = (
        np.argmax(osc_strengths)
        if not any(np.array(osc_strengths) > 0.1)
        else np.argwhere(np.array(osc_strengths) > 0.1)[0][0]
    )

    tdms = [
        cp.sqrt(2)
        * cp.asarray(occ_orbits).dot(cp.asarray(molecule_td.xy[state_id][0])).dot(cp.asarray(virt_orbits).T)
        for state_id in state_ids
    ]
    tdms_np = [tdm.get() for tdm in tdms]
    opa_overlap = _as_numpy(molecule_mf.get_ovlp()) if quantum_dict["OPA"] else None

    tddft_output = {}
    if quantum_dict["exc"]:
        tddft_output["exc"] = np.array(exc_energies)
    if quantum_dict["tdm"]:
        tddft_output["tdm"] = np.array(tdms_np)
    if quantum_dict["dip"]:
        tddft_output["dip"] = np.array(trans_dipoles)
    if quantum_dict["quad"]:
        tddft_output["quad"] = np.array(trans_quadpoles)
    if quantum_dict["osc"]:
        tddft_output["osc"] = np.array(osc_strengths)
    if quantum_dict["idx"]:
        tddft_output["idx"] = osc_idx

    if quantum_dict["mull_pops"] or quantum_dict["mull_chrgs"]:
        tddft_output["mull_pops"], tddft_output["mull_chrgs"] = do_mulliken_analysis(
            molecule_mf,
            molecule_mol,
            tdms_np,
            state_ids=state_ids,
            overlap=opa_overlap,
        )

    if quantum_dict["OPA"]:
        tddft_output["OPA"] = do_orbital_participation_analysis(
            molecule_mol,
            molecule_mf,
            tdms_np,
            fragments,
            overlap=opa_overlap,
        )

    return tddft_output


def do_tddft_cpu(
    molecule_mol,
    molecule_mf,
    occ_orbits,
    virt_orbits,
    quantum_dict,
    fragments=None,
    state_ids=None,
    TDA=False,
    singlet=True,
):
    state_ids = [0] if state_ids is None else state_ids
    nstates = len(state_ids)

    if quantum_dict["OPA"]:
        _validate_opa_reference(molecule_mol, molecule_mf, fragments, TDA, singlet)
    molecule_td = molecule_mf.TDA() if TDA else molecule_mf.TDDFT()
    if quantum_dict["OPA"] and getattr(molecule_td, "singlet", None) is not True:
        raise ValueError("OPA requires a singlet TDA solver")
    molecule_td = molecule_td.run(nstates=nstates)

    exc_energies = [molecule_td.e[state_id] for state_id in state_ids]
    trans_dipoles = [molecule_td.transition_dipole()[state_id] for state_id in state_ids]
    trans_quadpoles = [molecule_td.transition_quadrupole()[state_id] for state_id in state_ids]

    osc_strengths = [
        2 / 3 * exc_energies[i] * np.linalg.norm(trans_dipoles[i]) ** 2
        for i in range(len(exc_energies))
    ]
    osc_idx = (
        np.argmax(osc_strengths)
        if not any(np.array(osc_strengths) > 0.1)
        else np.argwhere(np.array(osc_strengths) > 0.1)[0][0]
    )

    tdms = [
        np.sqrt(2)
        * np.asarray(occ_orbits).dot(np.asarray(molecule_td.xy[state_id][0])).dot(np.asarray(virt_orbits).T)
        for state_id in state_ids
    ]
    opa_overlap = _as_numpy(molecule_mf.get_ovlp()) if quantum_dict["OPA"] else None

    tddft_output = {}
    if quantum_dict["exc"]:
        tddft_output["exc"] = np.array(exc_energies)
    if quantum_dict["tdm"]:
        tddft_output["tdm"] = np.array(tdms)
    if quantum_dict["dip"]:
        tddft_output["dip"] = np.array(trans_dipoles)
    if quantum_dict["quad"]:
        tddft_output["quad"] = np.array(trans_quadpoles)
    if quantum_dict["osc"]:
        tddft_output["osc"] = np.array(osc_strengths)
    if quantum_dict["idx"]:
        tddft_output["idx"] = osc_idx

    if quantum_dict["mull_pops"] or quantum_dict["mull_chrgs"]:
        tddft_output["mull_pops"], tddft_output["mull_chrgs"] = do_mulliken_analysis(
            molecule_mf,
            molecule_mol,
            tdms,
            state_ids=state_ids,
            overlap=opa_overlap,
        )

    if quantum_dict["OPA"]:
        tddft_output["OPA"] = do_orbital_participation_analysis(
            molecule_mol,
            molecule_mf,
            tdms,
            fragments,
            overlap=opa_overlap,
        )

    return tddft_output


def do_mulliken_analysis(molecule_mf, molecule_mol, molecule_tdms, state_ids=None, overlap=None):
    state_ids = [0] if state_ids is None else state_ids
    atom_pops, atom_charges = [], []
    if overlap is None:
        overlap = molecule_mf.get_ovlp()

    for index in range(len(state_ids)):
        tdm = molecule_tdms[index]
        assert tdm.shape == (molecule_mol.nao, molecule_mol.nao)
        pop, charges = mulliken_pop(molecule_mol, overlap, tdm)
        atom_pops.append(pop)
        atom_charges.append(charges)

    return atom_pops, atom_charges


def mulliken_pop(mol, overlap, density_matrix):
    ao_pops = np.einsum("ij,ji->i", density_matrix, overlap).real
    ao_to_atom = np.array([label[0] for label in mol.ao_labels(fmt=None)])

    atom_pops = np.zeros(mol.natm)
    for ao_idx in range(mol.nao):
        atom_pops[ao_to_atom[ao_idx]] += ao_pops[ao_idx]

    atom_charges = mol.atom_charges() - atom_pops
    return atom_pops, atom_charges


def _as_numpy(value):
    return np.asarray(value.get() if hasattr(value, "get") else value)


def _validate_opa_reference(mol, mf, fragments, tda, singlet):
    if not tda or not singlet or mol.spin != 0:
        raise ValueError("OPA requires restricted singlet TDA")
    occupations = _as_numpy(mf.mo_occ)
    if (occupations.ndim != 1 or
            not np.all(np.isclose(occupations, 0) | np.isclose(occupations, 2))):
        raise ValueError("OPA requires a closed-shell restricted reference")
    if not fragments:
        raise ValueError("OPA requires a complete fragment assignment")


def do_orbital_participation_analysis(molecule_mol, molecule_mf, tdms, fragments, overlap=None):
    if not fragments or any(len(fragment) == 0 for fragment in fragments):
        raise ValueError("OPA requires nonempty fragments covering all atoms")
    atom_fragments = np.full(molecule_mol.natm, -1, dtype=int)
    for frag_id, indices in enumerate(fragments):
        for atom in indices:
            if (not isinstance(atom, (int, np.integer)) or isinstance(atom, (bool, np.bool_))
                    or atom < 0 or atom >= molecule_mol.natm):
                raise ValueError(f"Invalid OPA fragment atom index: {atom}")
            if atom_fragments[atom] != -1:
                raise ValueError(f"OPA fragment atom {atom} is assigned more than once")
            atom_fragments[atom] = frag_id
    if np.any(atom_fragments < 0):
        raise ValueError("OPA fragments must cover all atoms")

    ao2atom = np.asarray([label[0] for label in molecule_mol.ao_labels(fmt=None)])
    if (len(ao2atom) != molecule_mol.nao or np.any(ao2atom < 0)
            or np.any(ao2atom >= molecule_mol.natm)):
        raise ValueError("Invalid OPA AO-to-atom mapping")
    ao_fragments = atom_fragments[ao2atom]
    overlap = _as_numpy(molecule_mf.get_ovlp() if overlap is None else overlap)
    nao = molecule_mol.nao
    if (overlap.shape != (nao, nao) or not np.all(np.isfinite(overlap))
            or not np.allclose(overlap, overlap.conj().T, rtol=1e-10, atol=1e-12)):
        raise ValueError("OPA overlap matrix must be finite and Hermitian")
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    if eigenvalues[-1] <= 0 or eigenvalues[0] <= 1e-10 * eigenvalues[-1]:
        raise ValueError("OPA overlap matrix is not positive definite or is ill-conditioned")
    sqrt_overlap = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.conj().T

    result = []
    for tdm in tdms:
        tdm = _as_numpy(tdm)
        if tdm.shape != (nao, nao) or not np.all(np.isfinite(tdm)):
            raise ValueError("OPA transition density has invalid shape or values")
        transformed = sqrt_overlap @ tdm @ sqrt_overlap
        weights = np.abs(transformed) ** 2
        total = weights.sum()
        if not np.isfinite(total) or total <= np.finfo(float).tiny:
            raise ValueError("OPA transition density has zero or non-finite norm")
        matrix = np.zeros((len(fragments), len(fragments)))
        np.add.at(matrix, (ao_fragments[:, None], ao_fragments[None, :]), weights)
        result.append(matrix / total)
    return result


def constrained_optimization(mf, molecule_idx, freeze_atom_string):
    from pyscf.geomopt.geometric_solver import optimize

    constraints_file = f"constraints_{molecule_idx}.txt"
    with open(constraints_file, "w") as f:
        f.write("$freeze\n")
        f.write("xyz " + freeze_atom_string)

    params = {
        "constraints": constraints_file,
        "verbose": 0,
    }

    gradients = []

    def callback(envs):
        gradients.append(envs["gradients"])

    molecule_eq = optimize(mf, maxsteps=10, callback=callback, **params)
    subprocess.run(f"rm -f {constraints_file}", shell=True)

    return molecule_eq
