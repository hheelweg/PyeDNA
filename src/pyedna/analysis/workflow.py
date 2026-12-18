"""High-level trajectory-analysis workflow orchestration."""

from pyedna.analysis.io import (
    AnalysisJsonlWriter,
    analysis_run_in_directory,
    append_classical_interaction_results,
    append_classical_results,
    append_quantum_interaction_results,
    append_quantum_results,
    create_analysis_run,
    write_manifest,
)
from pyedna.analysis.serialization import build_result_schemas
from pyedna.analysis.classical import run_classical_jobs, summarize_classical_result
from pyedna.analysis.interactions import (
    run_classical_interactions,
    run_quantum_interactions,
    summarize_interaction_result,
)
from pyedna.analysis.quantum.jobs import run_quantum_jobs, summarize_quantum_result
from pyedna.analysis.runtime import configure_thread_environment, detect_runtime_resources
from pyedna.trajectory.structure import build_group_fragments, build_groups, load_qm_truncation
from pyedna.trajectory.trajectory import (
    load_config,
    load_trajectory,
    resolve_analysis_trajectories,
    validate_frame_interval,
)


def run_trajectory_analysis(config_file="traj.toml"):
    cfg = load_config(config_file)
    traj_cfg = cfg["trajectory"]
    trajectories = resolve_analysis_trajectories(cfg)
    quantum_defaults = cfg.get("quantum_defaults", {})
    resources = detect_runtime_resources()
    configure_thread_environment(resources.num_cpus)

    attachments = cfg.get("attachments", [])
    optimize_caps = traj_cfg.get(
        "optimize_caps",
        quantum_defaults.get("optimize_caps", False),
    )
    truncations = {}
    for attachment in attachments:
        if attachment.get("qm_truncation", False):
            if optimize_caps:
                raise ValueError("QM truncation requires optimize_caps = false")
            dye = attachment["dye"]
            if dye not in truncations:
                truncations[dye] = load_qm_truncation(dye)
    if truncations:
        cfg["_qm_truncations"] = {
            str(item["residue"]): {"dye": item["dye"], "definition": truncations[item["dye"]]}
            for item in attachments if item.get("qm_truncation", False)
        }
    basis = traj_cfg.get("basis", quantum_defaults.get("basis", "6-31g"))
    analysis_run = create_analysis_run(cfg, config_file=config_file)
    write_manifest(cfg, analysis_run, trajectories=trajectories)
    result_schemas = build_result_schemas(cfg)
    print(f"Analysis output: {analysis_run.directory}")
    print(
        "Runtime resources: "
        f"{resources.num_cpus} CPU cores, {resources.num_gpus} visible GPU(s)"
    )

    multi_trajectory = (
        len(trajectories) > 1
        or trajectories[0]["analysis_directory"] is not None
    )
    for target in trajectories:
        traj = load_trajectory(target["topology_file"], target["trajectory_file"])
        start, stop = validate_frame_interval(
            traj_cfg["frame_interval"],
            traj.num_frames,
        )
        target_run = analysis_run
        if multi_trajectory:
            target_run = analysis_run_in_directory(
                analysis_run,
                analysis_run.directory / target["analysis_directory"],
            )
        metadata = _trajectory_metadata(target) if multi_trajectory else None
        print(
            "Analyzing trajectory "
            f"{target['trajectory_index']}: {target['trajectory_file']}"
        )

        frame_stride = traj_cfg.get("frame_stride", 1)
        with AnalysisJsonlWriter(target_run, result_schemas) as writer:
            for frame in range(start, stop + 1, frame_stride):
                analyze_frame(
                    cfg,
                    traj,
                    frame,
                    target_run,
                    attachments=attachments,
                    optimize_caps=optimize_caps,
                    basis=basis,
                    resources=resources,
                    metadata=metadata,
                    writer=writer,
                    truncations=truncations,
                )

    return analysis_run


def analyze_frame(
    config,
    traj,
    frame,
    analysis_run,
    attachments=None,
    optimize_caps=False,
    basis="6-31g",
    resources=None,
    metadata=None,
    writer=None,
    truncations=None,
):
    resources = detect_runtime_resources() if resources is None else resources
    attachment_snapshots = {}
    attachment_mols = {}
    qm_attachment_mols = {}

    for attachment in attachments or config.get("attachments", []):
        residue = attachment["residue"]
        snapshot = traj.get_capped_attachment_snapshot(
            frame=frame,
            initial_residue=residue,
            dye=attachment["dye"],
            cap_type=attachment.get("cap", "H"),
            optimize_caps=optimize_caps,
            basis=basis,
            resources=resources,
        )
        attachment_snapshots[residue] = snapshot
        attachment_mols[residue] = snapshot.molecule
        if attachment.get("qm_truncation", False):
            if optimize_caps:
                raise ValueError("QM truncation requires optimize_caps = false")
            dye = attachment["dye"]
            definition = truncations[dye] if truncations is not None else load_qm_truncation(dye)
            qm_attachment_mols[residue] = traj.get_truncated_qm_molecule(
                frame, residue, dye, attachment.get("cap", "H"), definition, basis=basis,
            )
        else:
            qm_attachment_mols[residue] = snapshot.molecule

    groups = build_groups(config, attachment_mols, basis=basis)
    qm_groups = build_groups(config, qm_attachment_mols, basis=basis) if any(
        item.get("qm_truncation", False) for item in (attachments or config.get("attachments", []))
    ) else groups
    group_fragments = build_group_fragments(config, qm_attachment_mols)

    for name, mol in groups.items():
        print(
            f"Frame {frame}: group {name}, "
            f"{mol.natm} atoms, charge {mol.charge}"
        )

    classical_results = run_classical_jobs(
        config,
        groups,
        frame,
        attachment_snapshots=attachment_snapshots,
    )
    if writer is None:
        append_classical_results(analysis_run, classical_results, metadata=metadata)

    for result in classical_results:
        print(summarize_classical_result(result))

    quantum_results = run_quantum_jobs(
        config,
        qm_groups,
        frame,
        group_fragments=group_fragments,
        resources=resources,
    )
    if writer is None:
        append_quantum_results(analysis_run, quantum_results, metadata=metadata)

    for result in quantum_results:
        print(summarize_quantum_result(result))

    quantum_interaction_results = run_quantum_interactions(config, quantum_results)
    if writer is None:
        append_quantum_interaction_results(
            analysis_run,
            quantum_interaction_results,
            metadata=metadata,
        )

    for result in quantum_interaction_results:
        print(summarize_interaction_result(result))

    classical_interaction_results = run_classical_interactions(
        config,
        groups=groups,
        frame=frame,
        attachment_snapshots=attachment_snapshots,
    )
    if writer is None:
        append_classical_interaction_results(
            analysis_run,
            classical_interaction_results,
            metadata=metadata,
        )

    for result in classical_interaction_results:
        print(summarize_interaction_result(result))

    if writer is not None:
        writer.write_frame(
            frame,
            classical=classical_results,
            classical_interactions=classical_interaction_results,
            quantum=quantum_results,
            quantum_interactions=quantum_interaction_results,
        )

    return {
        "groups": groups,
        "classical": classical_results,
        "quantum": quantum_results,
        "quantum_interactions": quantum_interaction_results,
        "classical_interactions": classical_interaction_results,
    }


def _trajectory_metadata(target):
    return {
        "trajectory_index": target["trajectory_index"],
        "structure": target["structure"],
        "structure_directory": target["structure_directory"],
    }
