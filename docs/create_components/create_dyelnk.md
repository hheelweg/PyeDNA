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

This example uses the stock GAFF2 `C3G` dye and `DE` linker names from the sample `create_dye` and `create_linker` configurations. The DFT-refitted `CY3` and `CY5` dyes also work directly with stock `-CH2-` linkers (`C3`, `C6`, `DE`). The corresponding component files must already exist in `libraries.dye_dir` and `libraries.linker_dir`.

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

## Automatic Linker Retyping for Refitted `CY3` / `CY5`

Refitted dyes with custom atom types (`CY3`, `CY5`) ship an optional `<dye>.linker_types.toml` next to `<dye>.mol2` that maps the linker's dye-attaching `-CH2-` (`c3` → `yk`/`zk`, bonded `hc` → `hx`). During dye-linker assembly and MD preparation, PyeDNA validates that the linker attaches via a `c3` carbon with `hc` hydrogens and applies the retyping automatically per attachment — so `C3`, `C6`, `DE`, and any future `-CH2-` linker work directly with `CY3` and `CY5` without duplicating linker library entries.

## Limitations / Troubleshooting

Missing MOL2, FRCMOD, `.attach`, or compatibility FRCMOD files are reported before assembly. PyeDNA rejects dye-linker assemblies with severe all-atom steric clashes before passing the linked MOL2 to `parmchk2`, ACPYPE, HADDOCK, or MD preparation. `parmchk2` output is written to a log file when linked FRCMOD generation fails.
