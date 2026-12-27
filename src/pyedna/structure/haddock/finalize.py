"""Post-process HADDOCK docking output into final structure files."""

import json
import math
from pathlib import Path
import shutil
from collections import defaultdict

import pandas as pd

from ..pdb import set_chain_and_segid

from ..clusterer import Clusterer


ATTACHMENT_TARGET_A = 1.5
ATTACHMENT_MIN_DISTANCE_A = 1.2
ATTACHMENT_MAX_DISTANCE_A = 2.3



def _pdb_coordinates(pdb):
    coordinates = {}

    for line in Path(pdb).read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        key = (line[72:76].strip(), int(line[22:26]), line[12:16].strip())
        coordinates[key] = (
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54]),
        )

    return coordinates


def _distance(coord1, coord2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(coord1, coord2)))


def _dye_haddock_atom(instance, resname, resid, atom):
    mapping = pd.read_csv(instance.mapping)
    match = mapping[
        (mapping["original_resname"].astype(str) == str(resname))
        & (mapping["original_resid"].astype(int) == int(resid))
        & (mapping["original_name"].astype(str) == str(atom))
    ]

    if len(match) != 1:
        raise ValueError(
            f"{instance.name}: expected one HADDOCK mapping for "
            f"{resname} {resid} {atom}, found {len(match)}"
        )

    return str(match.iloc[0]["haddock_name"])


def _raw_attachment_selector(bond, side, instances_by_name, dna_segid="A"):
    atom_type = bond[f"{side}_type"]
    atom = str(bond[f"{side}_atom"])
    resid = int(bond[f"{side}_resid"])

    if atom_type == "dna":
        return {
            "type": atom_type,
            "instance": "",
            "resname": str(bond[f"{side}_resname"]),
            "resid": resid,
            "atom": atom,
            "segid": dna_segid,
            "pdb_resid": resid,
            "pdb_atom": atom,
        }

    if atom_type != "dye":
        raise ValueError(f"Unsupported attachment bond type {atom_type!r}")

    instance_name = str(bond[f"{side}_instance"])
    instance = instances_by_name[instance_name]
    haddock_atom = _dye_haddock_atom(
        instance,
        bond[f"{side}_resname"],
        resid,
        atom,
    )

    return {
        "type": atom_type,
        "instance": instance_name,
        "resname": str(bond[f"{side}_resname"]),
        "resid": resid,
        "atom": atom,
        "segid": instance.segid,
        "pdb_resid": 1,
        "pdb_atom": haddock_atom,
    }


def _final_attachment_selector(bond, side, residue_map):
    instance = str(bond[f"{side}_instance"])
    resid = int(bond[f"{side}_resid"])
    atom_type = str(bond[f"{side}_type"])
    key = (atom_type, instance, resid)

    if key not in residue_map:
        raise KeyError(f"Could not map attachment restraint residue {key}")

    return {
        "type": atom_type,
        "instance": instance,
        "resname": str(bond[f"{side}_resname"]),
        "resid": resid,
        "atom": str(bond[f"{side}_atom"]),
        "segid": "A",
        "pdb_resid": residue_map[key],
        "pdb_atom": str(bond[f"{side}_atom"]),
    }


def _format_restraint_atom(selector):
    source = selector["instance"] or "DNA"
    return (
        f"{source}:{selector['resname']}:{selector['resid']}:"
        f"{selector['atom']}"
    )


def _attachment_restraints_from_bonds(
    bond_file,
    instances,
    residue_map=None,
    dna_segid="A",
):
    bonds = pd.read_csv(bond_file, keep_default_na=False)
    instances_by_name = {instance.name: instance for instance in instances}
    restraints = []

    for index, bond in bonds.iterrows():
        if residue_map is None:
            left = _raw_attachment_selector(bond, "left", instances_by_name, dna_segid)
            right = _raw_attachment_selector(bond, "right", instances_by_name, dna_segid)
        else:
            left = _final_attachment_selector(bond, "left", residue_map)
            right = _final_attachment_selector(bond, "right", residue_map)

        restraints.append({
            "restraint": index + 1,
            "left": left,
            "right": right,
        })

    return restraints


def _measure_attachment_restraints(
    pdb,
    restraints,
    target=ATTACHMENT_TARGET_A,
    min_distance=ATTACHMENT_MIN_DISTANCE_A,
    max_distance=ATTACHMENT_MAX_DISTANCE_A,
):
    coordinates = _pdb_coordinates(pdb)
    rows = []

    for restraint in restraints:
        left, right = restraint["left"], restraint["right"]
        left_key = (left["segid"], left["pdb_resid"], left["pdb_atom"])
        right_key = (right["segid"], right["pdb_resid"], right["pdb_atom"])
        distance = None
        violation = None
        status = "ok"

        if left_key not in coordinates:
            status = f"missing atom {_format_restraint_atom(left)}"
        elif right_key not in coordinates:
            status = f"missing atom {_format_restraint_atom(right)}"
        else:
            distance = _distance(coordinates[left_key], coordinates[right_key])
            violation = max(min_distance - distance, 0.0, distance - max_distance)

        valid = status == "ok" and violation <= 0.0
        rows.append({
            "model": Path(pdb).name,
            "restraint": restraint["restraint"],
            "atom1": _format_restraint_atom(left),
            "atom2": _format_restraint_atom(right),
            "distance_A": distance,
            "target_A": target,
            "lower_bound_A": min_distance,
            "upper_bound_A": max_distance,
            "violation_A": violation,
            "valid": valid,
            "status": status,
        })

    return rows


def _summarize_attachment_validation(rows):
    valid_flags = [row["valid"] for row in rows]
    violations = [
        row["violation_A"] for row in rows
        if row["violation_A"] is not None
    ]

    return {
        "all_restraints_valid": bool(valid_flags) and all(valid_flags),
        "number_of_violated_restraints": sum(not flag for flag in valid_flags),
        "max_restraint_violation": max(violations, default=None),
        "total_restraint_violation": sum(violations),
    }


def _validate_attachment_models(
    model_paths,
    restraints,
    output_csv=None,
    model_names=None,
    target=ATTACHMENT_TARGET_A,
    min_distance=ATTACHMENT_MIN_DISTANCE_A,
    max_distance=ATTACHMENT_MAX_DISTANCE_A,
):
    rows, summaries = [], []

    model_names = model_names or [Path(pdb).name for pdb in model_paths]

    for pdb, model_name in zip(model_paths, model_names):
        model_rows = _measure_attachment_restraints(
            pdb,
            restraints,
            target=target,
            min_distance=min_distance,
            max_distance=max_distance,
        )
        for row in model_rows:
            row["model"] = model_name
        summary = _summarize_attachment_validation(model_rows)
        for row in model_rows:
            row.update(summary)
        summary["model"] = model_name
        rows.extend(model_rows)
        summaries.append(summary)

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_csv, index=False)
        print(f"Wrote {output_csv}")

    return pd.DataFrame(summaries)


def _select_best_models(
    run_dir,
    output_dir,
    top=5,
    structure_name="dna_dyes",
    instances=None,
    bond_file=None,
    validation_output=None,
):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    flexref_dir = run_dir / "3_flexref"
    capri_file = run_dir / "4_caprieval" / "capri_ss.tsv"

    if not capri_file.exists():
        raise FileNotFoundError(f"Missing CAPRI file: {capri_file}")

    df = pd.read_csv(capri_file, sep="\t")
    columns = ["vdw", "elec", "bonds", "angles", "dihe", "improper"]
    missing = [column for column in columns + ["model"] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing CAPRI columns: {missing}")

    df["geometry_score"] = df[columns].sum(axis=1)
    ranked = df.sort_values("geometry_score").reset_index(drop=True)

    if bond_file is not None:
        if instances is None:
            raise ValueError("instances are required when validating attachment restraints")

        restraints = _attachment_restraints_from_bonds(bond_file, instances)
        model_paths = [flexref_dir / model for model in ranked["model"]]
        validation_output = validation_output or run_dir.parent / "attachment_validation.csv"
        validation = _validate_attachment_models(
            model_paths,
            restraints,
            output_csv=validation_output,
            model_names=list(ranked["model"]),
        )
        ranked = ranked.merge(validation, on="model", how="left")
        ranked["all_restraints_valid"] = ranked["all_restraints_valid"].fillna(False)
        total_models = len(ranked)
        valid_models = int(ranked["all_restraints_valid"].sum())
        rejected = total_models - valid_models

        print(f"{total_models} models evaluated")
        print(f"{valid_models} satisfy all attachment restraints")
        print(f"{rejected} rejected")

        ranked = ranked[ranked["all_restraints_valid"]].reset_index(drop=True)
        if ranked.empty:
            raise RuntimeError(
                "No HADDOCK models satisfy all attachment restraints; "
                f"see {validation_output}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob(f"{structure_name}_*.pdb"):
        old.unlink()

    nmodels = min(top, len(ranked))

    for i, model in enumerate(ranked["model"].iloc[:nmodels], start=1):
        src = flexref_dir / model
        dst = output_dir / f"{structure_name}_{i}.pdb"

        if not src.exists():
            raise FileNotFoundError(f"Missing flexref model: {src}")

        shutil.copy2(src, dst)

    if nmodels < top:
        print(f"Only {nmodels} valid models available for requested top={top}")

    print(f"Selected top {nmodels} valid models in {output_dir}")
    return ranked.iloc[:nmodels].copy()

def _get_clusters(
    structure_dir,
    output_dir,
    structure_name,
    dye_names=["CY3", "CY5"],
    major_atoms=[["CY3", "N1", "N2"], ["CY5", "N1", "N2"], ["C3G", "N1", "N2"], ["C5G", "N1", "N2"]],  # Orient the principal major axis    (NOTE: This does not define the principal axis,
    minor_atoms=[["CY3", "N1", "C2"], ["CY5", "N1", "C2"], ["C3G", "N1", "C2"], ["C5G", "N1", "C2"]],  # Orient the principal minor axis            but standardises eigenvector direction)
    N_res_rad=0,                               # Number of environment residues on each side of dye to include as features
    weight_mode="DisplacementPrincipalAxes",   # Set structure of weights
    ws=[1/3, 1.0],                             # Weights of weight_mode
    min_cluster_size=4,                        # Minimum size to be classed a cluster
    min_samples=2                              # Defines core distance k (larger penalises sparse regions,
                                               #                          smaller allows easier connectivity)
):

    # Construct clusterer 
    clust = Clusterer(structure_name, 
                      dye_names, 
                      structure_dir=structure_dir, 
                      output_dir=output_dir,
                      major_atoms=major_atoms,
                      minor_atoms=minor_atoms,
                      N_res_rad=N_res_rad)
                    
    # Extract features 
    features = clust.get_features()

    # Make weights 
    weights = clust.make_weights(weight_mode, ws)

    # Cluster features 
    clust_labels, N_clust = clust.cluster(features, weights, min_cluster_size, min_samples) 

    # Save cluster results 
    df = pd.DataFrame(features)
    df.insert(0, "clust_labels", clust_labels)
    clust_path = output_dir / "clusters.csv"
    df.to_csv(clust_path, index=False)

    # Create and save reverse map for cluster labels
    reverse_map = defaultdict(list)
    for i, label in enumerate(clust_labels, start=1):
        reverse_map[int(label)].append(i)
    clust_path = output_dir / "cluster_models.json"
    with open(clust_path, "w") as f:
        json.dump(dict(reverse_map), f, indent=4)

    return clust, features, clust_labels, weights


def _plot_clusters(
    clust,
    output_dir,
    features,
    clust_labels,
    dye1=0, 
    dye2=1,
    featureA="dist",
    featureB="n1_n2",
    plot_name="clusters"
):
    clust.plot_clusters(features, clust_labels, 
                      featureA, featureA, 
                      featureB, featureB,
                      plot_name, output_dir,
                      dye1=dye1, dye2=dye2)


def _cluster_models(
    config,
    structure_dir,
    output_dir,
    structure_name,
    major_atoms=[["CY3", "N1", "N2"],
                 ["CY5", "N1", "N2"],
                 ["C3G", "N1", "N2"],
                 ["C5G", "N1", "N2"]],   # Orient the principal major axis    (NOTE: This does not define the principal axis, but standardises eigenvector direction)
    minor_atoms=[["CY3", "N1", "C2"],
                 ["CY5", "N1", "C2"],
                 ["C3G", "N1", "C2"],
                 ["C5G", "N1", "C2"]],   # Orient the principal major axis            
    N_res_rad=0,                               # Number of environment residues on each side of dye to include as features
    weight_mode="DisplacementPrincipalAxes",   # Set structure of weights
    ws=[1/3, 1.0],                             # Weights of weight_mode
    min_cluster_size=4,                        # Minimum size to be classed a cluster
    min_samples=2,                             # Defines core distance k (larger penalises sparse regions, smaller allows easier connectivity)
    plot_dye1=0, 
    plot_dye2=1,
    plot_featureA="dist",
    plot_featureB="n1_n2",
    plot_name="clusters",
):  
    # Make directory for cluster information
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get dye names from config
    dye_names = [attachment.dye for attachment in config.attachments]

    # Perform clustering
    clust, features, clust_labels, weights = _get_clusters(structure_dir, output_dir,
                                                    structure_name, dye_names,
                                                    major_atoms, minor_atoms,
                                                    N_res_rad, 
                                                    weight_mode, ws,
                                                    min_cluster_size, min_samples)

    # Plot clusters
    _plot_clusters(clust, output_dir, features, clust_labels, plot_dye1, plot_dye2, 
                    plot_featureA, plot_featureB, plot_name)



def _atom_key(line):
    return line[21].strip(), int(line[22:26]), line[17:20].strip(), line[12:16].strip()


def _set_atom_name(line, name):
    return line[:12] + f"{name:>4s}" + line[16:]


def _set_resname(line, name):
    return line[:17] + f"{name:>3s}" + line[20:]


def _set_resid(line, resid):
    return line[:22] + f"{resid:4d}" + line[26:]


def _set_serial(line, serial):
    return f"{line[:6]}{serial:5d}{line[11:]}"


def _make_ter(last_atom, serial):
    return (
        f"TER   {serial:5d}      "
        f"{last_atom[17:20]} "
        f"{last_atom[21]}"
        f"{last_atom[22:26]}"
        f"{last_atom[26]}"
    )


def _group_template_residues(dna_template):
    groups, current_key, current_lines = [], None, []

    for line in Path(dna_template).read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        key = line[21].strip(), int(line[22:26]), line[26], line[17:20].strip()

        if current_key is not None and key != current_key:
            groups.append((current_key, current_lines))
            current_lines = []

        current_key = key
        current_lines.append(line)

    if current_lines:
        groups.append((current_key, current_lines))

    return groups


def _write_final_bonds(bond_file, output, residue_map, instances):
    bond_file, output = Path(bond_file), Path(output)
    bonds = pd.read_csv(bond_file, keep_default_na=False)
    final = []

    for _, bond in bonds.iterrows():
        left_key = (bond["left_type"], bond["left_instance"], int(bond["left_resid"]))
        right_key = (bond["right_type"], bond["right_instance"], int(bond["right_resid"]))

        if left_key not in residue_map:
            raise KeyError(f"Could not map bond residue {left_key}")
        if right_key not in residue_map:
            raise KeyError(f"Could not map bond residue {right_key}")

        final.append({
            "resid1": residue_map[left_key],
            "resname1": bond["left_resname"],
            "original_resid1": int(bond["left_resid"]),
            "atom1": bond["left_atom"],
            "resid2": residue_map[right_key],
            "resname2": bond["right_resname"],
            "original_resid2": int(bond["right_resid"]),
            "atom2": bond["right_atom"],
            "source1": bond["left_instance"] or "DNA",
            "source2": bond["right_instance"] or "DNA",
        })

    # Add bonds between different residues within composite dyes
    for instance in instances:
        for bond in instance.definition.read_inter_residue_bonds():
            left_key = ("dye", instance.name, bond["resid1"])
            right_key = ("dye", instance.name, bond["resid2"])

            if left_key not in residue_map or right_key not in residue_map:
                raise KeyError(
                    f"{instance.name}: could not map internal bond "
                    f"{bond['resid1']}:{bond['atom1']} - {bond['resid2']}:{bond['atom2']}"
                )

            final.append({
                "resid1": residue_map[left_key],
                "resname1": bond["resname1"],
                "original_resid1": bond["resid1"],
                "atom1": bond["atom1"],
                "resid2": residue_map[right_key],
                "resname2": bond["resname2"],
                "original_resid2": bond["resid2"],
                "atom2": bond["atom2"],
                "source1": instance.name,
                "source2": instance.name,
            })

    pd.DataFrame(final).drop_duplicates(
        subset=["resid1", "atom1", "resid2", "atom2"]
    ).to_csv(output, index=False)

    print(f"Wrote {output}")
    return output


def _write_resid_mapping(output, attachments, residue_map, instances):
    """Write minimal structure-to-Amber residue mapping for attachments."""

    output = Path(output)
    attachments = attachments or []

    if not attachments:
        data = {"attachments": []}
    else:
        if len(attachments) != len(instances):
            raise ValueError(
                "Cannot write residue mapping: number of attachments "
                "does not match prepared dye instances"
            )

        records = []

        for attachment, instance in zip(attachments, instances):
            dye_key = ("dye", instance.name, 2)

            if dye_key not in residue_map:
                raise KeyError(f"Could not map dye residue {dye_key}")

            records.append({
                "dye": attachment.dye,
                "dna_residue": int(attachment.residue),
                "amber_residue": int(residue_map[dye_key]),
            })

        data = {"attachments": records}

    output.write_text(json.dumps(data, indent=4) + "\n")
    print(f"Wrote {output}")
    return output


def _reformat_docked_models(instances, dna_template, bonding_csv, structure_dir,
                           bond_file="haddock/bonds.csv", model_pattern="*.pdb",
                           attachments=None):
    dna_template, bonding_csv, structure_dir, bond_file = map(
        Path, (dna_template, bonding_csv, structure_dir, bond_file))

    for path in (dna_template, bonding_csv, bond_file):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    ter_after = set(pd.read_csv(bonding_csv)["ter_after_resid"].astype(int))
    template_groups = _group_template_residues(dna_template)

    ordered_instances = sorted(instances, key=lambda x: min(x.residues))
    insertion_blocks = []

    for instance in ordered_instances:
        start, end = min(instance.residues), max(instance.residues)

        if insertion_blocks and insertion_blocks[-1]["end"] + 1 == start:
            insertion_blocks[-1]["instances"].append(instance)
            insertion_blocks[-1]["end"] = end
        else:
            insertion_blocks.append({
                "insert_after": start - 1,
                "end": end,
                "instances": [instance],
            })

    insertions = {block["insert_after"]: block["instances"] for block in insertion_blocks}
    final_residue_map = None

    model_files = sorted(structure_dir.glob(model_pattern))
    if not model_files:
        raise FileNotFoundError(
            f"No selected HADDOCK models matching {model_pattern!r} in {structure_dir}"
        )

    for pdb in model_files:
        coordinates = [
            line for line in pdb.read_text().splitlines()
            if line.startswith(("ATOM  ", "HETATM"))
        ]

        docked_dna = {
            _atom_key(line): line for line in coordinates
            if line[72:76].strip() == "A"
        }

        dye_groups = {}

        for instance in instances:
            raw_dye = [line for line in coordinates if line[72:76].strip() == instance.segid]
            mapping = pd.read_csv(instance.mapping).reset_index(names="map_order")

            required = {"haddock_name", "original_name", "original_resname", "original_resid"}
            missing = required - set(mapping.columns)
            if missing:
                raise ValueError(f"{instance.mapping}: missing columns {sorted(missing)}")
            if mapping["haddock_name"].duplicated().any():
                raise ValueError(f"{instance.mapping}: haddock_name must be unique")
            if len(raw_dye) != len(mapping):
                raise ValueError(
                    f"{pdb.name}: {instance.name} has {len(raw_dye)} atoms; "
                    f"expected {len(mapping)}"
                )

            atom_map = mapping.set_index("haddock_name").to_dict("index")
            restored = []

            for line in raw_dye:
                name = line[12:16].strip()

                if name not in atom_map:
                    raise KeyError(f"{pdb.name}: no mapping for {instance.name} atom {name!r}")

                entry = atom_map[name]
                line = _set_atom_name(line, str(entry["original_name"]))
                line = _set_resname(line, str(entry["original_resname"]))
                line = _set_resid(line, int(entry["original_resid"]))
                line = set_chain_and_segid(line)

                restored.append((int(entry["original_resid"]), int(entry["map_order"]), line))

            attachment = instance.definition.read_attachment()
            residue_ids = sorted(
                mapping["original_resid"].astype(int).unique(),
                reverse=attachment["5'"].resid > attachment["3'"].resid)

            restored.sort(key=lambda x: x[1])
            groups = []

            for original_resid in residue_ids:
                lines = [line for resid, _, line in restored if resid == original_resid]
                if not lines:
                    raise ValueError(
                        f"{pdb.name}: incomplete residue grouping for {instance.name}"
                    )
                groups.append((original_resid, lines))

            dye_groups[instance.name] = groups

        groups, inserted = [], set()

        for group_key, template_lines in template_groups:
            _, original_resid, _, _ = group_key
            rebuilt = []

            for template_line in template_lines:
                key = _atom_key(template_line)

                if key not in docked_dna:
                    element = template_line[76:78].strip()
                    if element != "H":
                        raise KeyError(f"{pdb.name}: missing docked DNA heavy atom {key}")
                    continue

                docked_line = docked_dna[key]
                rebuilt.append(template_line[:30] + docked_line[30:54] + template_line[54:])

            if not rebuilt:
                raise ValueError(f"{pdb.name}: no atoms remain for DNA residue {original_resid}")

            groups.append({
                "lines": rebuilt,
                "ter": original_resid in ter_after,
                "type": "dna",
                "instance": "",
                "original_resid": original_resid,
            })

            for instance in insertions.get(original_resid, []):
                for dye_resid, dye_lines in dye_groups[instance.name]:
                    groups.append({
                        "lines": dye_lines,
                        "ter": False,
                        "type": "dye",
                        "instance": instance.name,
                        "original_resid": dye_resid,
                    })
                inserted.add(instance.name)

        expected = {instance.name for instance in instances}
        if inserted != expected:
            raise RuntimeError(f"{pdb.name}: failed to insert {sorted(expected - inserted)}")

        output, serial, residue_map = [], 1, {}

        for new_resid, group in enumerate(groups, start=1):
            key = (group["type"], group["instance"], group["original_resid"])
            residue_map[key] = new_resid
            rewritten = []

            for line in group["lines"]:
                line = set_chain_and_segid(line)
                line = _set_resid(line, new_resid)
                line = _set_serial(line, serial)
                rewritten.append(line)
                output.append(line)
                serial += 1

            if group["ter"]:
                output.append(_make_ter(rewritten[-1], serial))
                serial += 1

        if final_residue_map is None:
            final_residue_map = residue_map
        elif residue_map != final_residue_map:
            raise RuntimeError(f"{pdb.name}: residue numbering differs between selected models")

        output.append("END")
        pdb.write_text("\n".join(output) + "\n")
        print(f"Reformatted {pdb}")

    final_restraints = _attachment_restraints_from_bonds(
        bond_file,
        instances,
        residue_map=final_residue_map,
    )
    final_validation = _validate_attachment_models(
        model_files,
        final_restraints,
        output_csv=structure_dir / "attachment_validation.csv",
    )
    if not final_validation["all_restraints_valid"].all():
        raise RuntimeError(
            "One or more reformatted structures failed attachment validation; "
            f"see {structure_dir / 'attachment_validation.csv'}"
        )

    _write_final_bonds(bond_file, structure_dir / "bonds.csv", final_residue_map, instances)
    _write_resid_mapping(
        structure_dir.parent / "resid_mapping.json",
        attachments,
        final_residue_map,
        instances,
    )
