# Quantum Analysis Methodology

This page summarizes the scientific methods used in trajectory quantum analysis. For input configuration, outputs, units and execution, see [Analyze a Trajectory](../analyze_trajectory/analyze_traj.md).

## Molecular fragment construction and truncation

Quantum molecules are built from trajectory snapshots of dye attachments, with caps at their attachment sites. Optional dye-specific truncation removes specified atoms and adds hydrogen caps; the remaining atoms retain their snapshot coordinates. See [QM-specific molecular truncation](../analyze_trajectory/analyze_traj.md#qm-specific-molecular-truncation) for the required input and validation.

## DFT and implicit solvation

The PySCF backend performs ground-state DFT with an implicit-solvent PCM calculation using the COSMO method. The total SCF energy and molecular orbital energies and occupations can be requested as outputs.

## TDDFT and TDA

TDDFT or the Tamm–Dancoff approximation (TDA) can be applied to the ground-state calculation to obtain excited-state properties.

## Transition densities and moments

For restricted singlet TDA, the AO transition density used by PyeDNA is constructed from occupied and virtual orbital coefficients and excitation amplitudes as `T = sqrt(2) C_occ X C_virt^T`. Transition dipoles and quadrupoles are also available as outputs.

## Mulliken analysis

PyeDNA provides Mulliken-related transition-density populations and charges, including fragment summaries. A fuller description of their interpretation will be added here.

## Orbital participation analysis (OPA)

OPA partitions the full AO transition density after symmetric Löwdin orthogonalization. Given the AO overlap matrix `S`, it forms `T_tilde = S^(1/2) T S^(1/2)`. For hole fragment `A` and electron fragment `B`, the normalized weight is

```text
Omega[A,B] = sum_(mu in A, nu in B) |T_tilde[mu,nu]|^2 / ||T_tilde||_F^2
```

The matrix sums to one: diagonal elements describe local excitation character and off-diagonal elements describe charge-transfer character. PyeDNA currently restricts this analysis to restricted singlet TDA. The full transition density retains interference between orbital transitions. These weights have a different numerical meaning from earlier PyeDNA OPA results, which used individual orbital populations and omitted that interference. See the [OPA configuration](../analyze_trajectory/analyze_traj.md#quantum).

## Excitonic couplings

PyeDNA supports transition-density-based coupling between two quantum groups. Details of the coupling expressions and their interpretation will be added here.

## Fragment-orbital transfer integrals

For two selected fragment orbitals embedded in the joint reference AO basis, let `C` contain their coefficient columns and let `F_joint` and `S_joint` be the reference Fock and overlap matrices. PyeDNA forms

```text
F_frag = C† F_joint C
S_frag = C† S_joint C
t = (S_frag^(-1/2) F_frag S_frag^(-1/2))[0,1]
```

The reference Fock matrix includes the joint system's COSMO solvent potential. The signed HOMO–HOMO value is the electronic matrix element; PyeDNA does not negate it for a hole Hamiltonian. Individual orbital phases are arbitrary, so signs require a consistent phase convention before comparison across frames or combination with signed excitonic couplings. Near-degenerate orbitals can also rotate within their subspace. See [transfer-integral configuration and outputs](../analyze_trajectory/analyze_traj.md#interactions).

## Methodological limitations

The choice of QM fragment, caps, charge, basis and electronic structure settings affects the resulting properties. Fragment and reference solvent cavities differ even when their solvent settings match. Further discussion of these approximations and their validation will be added here.
