# Create Dye-Linker Composite (`create_dyelnk`)

## Purpose

`create_dyelnk` combines an existing dye definition with existing linker definitions into a reusable dye-linker attachment component. It does not parameterize a dye or linker from scratch; it loads component-library outputs and assembles them.

## What the Workflow Does

PyeDNA loads the dye MOL2 and attachment metadata, loads both linker variants and their `3CONNECT`/`5CONNECT` metadata, validates all referenced atom names, generates a low-clash assembled PDB using RDKit conformers for the linkers, writes a `tleap` input file, runs `tleap` to create a linked MOL2, validates the linked MOL2 for severe nonbonded steric overlaps, and runs `parmchk2` to create a linked FRCMOD.

The molecular order in the assembled component is 5' linker, dye, then 3' linker.

## Prerequisites

- `libraries.dye_dir` containing the selected dye MOL2/FRCMOD/attach files.
- `libraries.linker_dir` containing the selected linker 3' and 5' MOL2/FRCMOD/attach files.
- A DNA-linker compatibility parameter file at `<libraries.linker_dir>/connect/<dye_forcefield>/<dna_forcefield>/connectparams.frcmod` or legacy `connectparms.frcmod`.
- PyeDNA runtime configuration with `amber.ambertools_home` pointing to an AmberTools installation that provides `tleap` and `parmchk2`.

## User Input Required

**Required:** existing dye name, existing linker name, and the force-field identifiers used to resolve library files.

> **AUTHOR INPUT REQUIRED**
>
> Explain how users should choose compatible dye/linker combinations and how to recognize whether a linker was parameterized for the intended dye and DNA force fields.

## Minimal Configuration Example for `dyelnk.toml`

```toml
[dyelnk]
dye = "C3G"
linker = "DE"
dye_forcefield = "gaff2"
dna_forcefield = "OL24"
```

This example uses the stock GAFF2 `C3G` dye and `DE` linker names from the sample `create_dye` and `create_linker` configurations. For the DFT-refitted cyanine dyes, pair `CY3` with `CK` and `CY5` with `ZK`. The corresponding component files must already exist in `libraries.dye_dir` and `libraries.linker_dir`.

## Configuration Reference

| Field | Required | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `[dyelnk].dye` | required | none | Name/code of an existing dye in `libraries.dye_dir`. |
| `[dyelnk].linker` | required | none | Name/code of an existing linker in `libraries.linker_dir`. |
| `[dyelnk].dye_forcefield` | optional | `"gaff2"` | Library subdirectory identifier for the dye/linker force field. `leaprc.*` prefixes are normalized. |
| `[dyelnk].dna_forcefield` | optional | `"OL24"` | Library subdirectory identifier for the DNA force field (`"OL24"`, `"OL21"`, or `"OL15"`). |


## Generated Outputs

The default direct workflow writes:

- `<dye>_<linker>_assembled.pdb`
- `tleap_dyelnk.in`
- `<dye>_<linker>_linked.mol2`
- `<dye>_<linker>_linked.frcmod`
- `<dye>_<linker>_linked.parmchk2.log`

When called internally by `create_structure`, files are named with the attachment name, written under `structures/amber/`, and reused later by MD Amber preparation.

## How To Run

```bash
pyedna components create-dyelnk dyelnk.toml
```

If the config filename is omitted, PyeDNA uses `dyelnk.toml` in the current directory:

```bash
pyedna components create-dyelnk
```

On HPC systems, scheduler scripts may wrap this CLI command.

## Common Modifications Or Advanced Options

The public TOML interface currently exposes only component names and force-field identifiers. Linker conformer count is an internal default in the called Python method.

## Using Other Linkers with Refitted `CY3` / `CY5`

The bundled `CK` and `ZK` linkers are copies of the stock `C3` linker with the dye-attaching `-CH2-` retyped so Amber matches the DFT-refitted N–C terms in `CY3.frcmod` (`yn-yk`) and `CY5.frcmod` (`zn-zk`). To use another `-CH2-`-terminated linker (such as `C6` or `DE`) with refitted `CY3` or `CY5`:

1. Choose a new 2-character linker code (so 3'/5' residue names stay 3 characters, e.g. `Y6`/`Z6` for `C6`).
2. Copy the stock linker's `gaff2/<dna_forcefield>/` directory to `libraries.linker_dir/<new_code>/gaff2/<dna_forcefield>/` and rename the files and residue names inside the `.mol2` files (`<code>3`, `<code>5`).
3. In both `*3.mol2` and `*5.mol2`, change the dye-connecting carbon (`5CONNECT` in `*3.mol2`, `3CONNECT` in `*5.mol2`) from `c3` to `yk` (for `CY3`) or `zk` (for `CY5`), and change its two bonded hydrogens from `hc` to `hx`.
4. Keep `.attach` and `.frcmod` contents as-is; any remaining junction terms are supplied by `CY3.frcmod`/`CY5.frcmod` or `parmchk2` via `<dye>.atc` and `gaff2.dat`.

## Limitations / Troubleshooting

Missing MOL2, FRCMOD, `.attach`, or compatibility FRCMOD files are reported before assembly. PyeDNA rejects dye-linker assemblies with severe all-atom steric clashes before passing the linked MOL2 to `parmchk2`, ACPYPE, HADDOCK, or MD preparation. `parmchk2` output is written to a log file when linked FRCMOD generation fails.
