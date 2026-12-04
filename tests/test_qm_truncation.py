import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyedna.analysis.io import create_analysis_run
from pyedna.analysis.config import _validate_attachments
from pyedna.analysis.quantum.couplings import rebuild_pyscf_mol
from pyedna.analysis.quantum.jobs import _dft_settings, _group_payload
from pyedna.analysis.workflow import analyze_frame
from pyedna.config import get_config
from pyedna.trajectory.snapshot import Trajectory
from pyedna.trajectory.structure import build_group_fragments, load_qm_truncation, truncate_qm_atoms


class Atom:
    def __init__(self, index, name, element, position, resid=1):
        self.index, self.name, self.element, self.resid = index, name, element, resid
        self.position = np.array(position, dtype=float)
        self.bonds = []


def bond(a, b):
    edge = SimpleNamespace(atoms=(a, b))
    a.bonds.append(edge)
    b.bonds.append(edge)


class Atoms(list):
    def select_atoms(self, selection):
        name = selection.split()[1]
        return Atoms(a for a in self if a.name == name)


class TruncationTests(unittest.TestCase):
    def setUp(self):
        self.atoms = Atoms([Atom(0, 'C', 'C', [0, 0, 0]),
                            Atom(1, 'P', 'P', [2, 0, 0]),
                            Atom(2, 'O', 'O', [3, 0, 0]),
                            Atom(3, 'N', 'N', [0, 1, 0])])
        self.external = Atom(4, 'X', 'C', [0, 2, 0], resid=2)
        bond(self.atoms[0], self.atoms[1])
        bond(self.atoms[1], self.atoms[2])
        bond(self.atoms[0], self.atoms[3])
        bond(self.atoms[3], self.external)
        self.definition = {'fragment': {'charge': 0}, 'truncations': [
            {'remove_atoms': ['P', 'O'], 'cap_atom': 'C',
             'direction_atom': 'P', 'bond_length': 1.09}]}

    def test_geometry_and_cut_validation(self):
        retained, caps = truncate_qm_atoms(self.atoms, self.definition, ['N'])
        self.assertEqual([x[0] for x in retained], ['C', 'N'])
        np.testing.assert_array_equal(retained[0][1], self.atoms[0].position)
        np.testing.assert_allclose(caps[0][1], [1.09, 0, 0])
        bad = {'truncations': [dict(self.definition['truncations'][0], cap_atom='N')]}
        with self.assertRaisesRegex(ValueError, 'not bonded'):
            truncate_qm_atoms(self.atoms, bad, ['N'])
        bond(self.atoms[2], self.atoms[3])
        with self.assertRaisesRegex(ValueError, 'Undeclared truncation bond'):
            truncate_qm_atoms(self.atoms, self.definition, ['N'])

    def test_attachment_flag_validation(self):
        attachment = {'dye': 'test', 'residue': 1}
        _validate_attachments({'attachments': [attachment]})
        self.assertNotIn('qm_truncation', attachment)
        attachment['qm_truncation'] = 'true'
        with self.assertRaisesRegex(TypeError, 'qm_truncation'):
            _validate_attachments({'attachments': [attachment]})

    def test_load_definition_and_validate(self):
        with tempfile.TemporaryDirectory() as directory:
            dye = Path(directory) / 'test'
            dye.mkdir()
            path = dye / 'qm_truncation.toml'
            path.write_text('[fragment]\ncharge = 0\n[[truncations]]\n'
                            'remove_atoms = ["P"]\ncap_atom = "C"\n'
                            'direction_atom = "P"\nbond_length = 1.09\n')
            with patch('pyedna.trajectory.structure.get_config',
                       return_value=SimpleNamespace(libraries=SimpleNamespace(dye_dir=directory))):
                self.assertEqual(load_qm_truncation('test')['fragment']['charge'], 0)
                path.write_text(path.read_text().replace('1.09', '-1.09'))
                with self.assertRaisesRegex(ValueError, 'bond_length'):
                    load_qm_truncation('test')

    def test_molecule_payload_and_fragments(self):
        traj = Trajectory.__new__(Trajectory)
        traj.get_attachment_info = lambda residue: {'dye': 'test', 'amber_residue': 1, 'attach_atoms': ['N']}
        traj.extract_residue = lambda frame, residue: self.atoms
        # C + N + two H has odd electron count; charge 1 makes a closed-shell test molecule.
        self.definition['fragment']['charge'] = 1
        mol = traj.get_truncated_qm_molecule(0, 10, 'test', 'H', self.definition, basis='sto-3g')
        self.assertEqual((mol.natm, mol.charge, mol.spin, mol.nelectron), (4, 1, 0, 14))
        np.testing.assert_allclose(mol.atom_coord(2, unit='Angstrom'), [0, 2.01, 0])
        np.testing.assert_allclose(mol.atom_coord(3, unit='Angstrom'), [1.09, 0, 0])
        config = {'groups': [{'name': 'g', 'attachments': [10, 11]}]}
        fragments = build_group_fragments(config, {10: mol, 11: mol})['g']
        self.assertEqual(fragments[1].atom_indices, [4, 5, 6, 7])
        payload = _group_payload(mol, fragments[:1])
        settings = _dft_settings({'basis': 'sto-3g'}, payload)
        rebuilt = rebuild_pyscf_mol(payload['atoms'], settings)
        self.assertEqual((rebuilt.natm, rebuilt.charge, rebuilt.spin), (4, 1, 0))
        np.testing.assert_allclose(rebuilt.atom_coords(), mol.atom_coords())

    def test_workflow_keeps_classical_group_separate(self):
        original, reduced = object(), object()
        snapshot = SimpleNamespace(molecule=original)
        traj = SimpleNamespace(get_capped_attachment_snapshot=lambda **kw: snapshot,
                               get_truncated_qm_molecule=lambda *a, **kw: reduced)
        cfg = {'attachments': [{'residue': 1, 'dye': 'test', 'qm_truncation': True}],
               'groups': [{'name': 'g', 'attachments': [1]}]}
        classic, quantum = {'g': 'classical'}, {'g': 'quantum'}
        with patch('pyedna.analysis.workflow.build_groups', side_effect=[classic, quantum]), \
             patch('pyedna.analysis.workflow.build_group_fragments', return_value={}), \
             patch('pyedna.analysis.workflow.run_classical_jobs', return_value=[]) as c, \
             patch('pyedna.analysis.workflow.run_quantum_jobs', return_value=[]) as q, \
             patch('pyedna.analysis.workflow.run_classical_interactions', return_value=[]), \
             patch('pyedna.analysis.workflow.run_quantum_interactions', return_value=[]):
            # Provide a writer to avoid filesystem output.
            writer = SimpleNamespace(write_frame=lambda *a, **kw: None)
            # Groups need the fields used by the workflow status message.
            classic['g'] = SimpleNamespace(natm=4, charge=0)
            analyze_frame(cfg, traj, 0, None, writer=writer, resources=object(),
                          truncations={'test': self.definition})
            self.assertIs(c.call_args.args[1], classic)
            self.assertIs(q.call_args.args[1], quantum)

    def test_disabled_uses_original_groups(self):
        original = SimpleNamespace(natm=1, charge=0)
        traj = SimpleNamespace(get_capped_attachment_snapshot=lambda **kw: SimpleNamespace(molecule=original))
        cfg = {'attachments': [{'residue': 1, 'dye': 'test'}],
               'groups': [{'name': 'g', 'attachments': [1]}]}
        groups = {'g': original}
        with patch('pyedna.analysis.workflow.build_groups', return_value=groups) as build, \
             patch('pyedna.analysis.workflow.build_group_fragments', return_value={}), \
             patch('pyedna.analysis.workflow.run_classical_jobs', return_value=[]) as c, \
             patch('pyedna.analysis.workflow.run_quantum_jobs', return_value=[]) as q, \
             patch('pyedna.analysis.workflow.run_classical_interactions', return_value=[]), \
             patch('pyedna.analysis.workflow.run_quantum_interactions', return_value=[]):
            analyze_frame(cfg, traj, 0, None, writer=SimpleNamespace(write_frame=lambda *a, **kw: None),
                          resources=object())
            self.assertEqual(build.call_count, 1)
            self.assertIs(c.call_args.args[1], q.call_args.args[1])

    def test_manifest_records_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {'analysis': {'output_root': directory, 'name': 'run'},
                      '_qm_truncations': {'1': {'dye': 'test', 'definition': self.definition}}}
            run = create_analysis_run(config)
            self.assertEqual(json.loads(run.manifest_file.read_text())['qm_truncations'],
                             config['_qm_truncations'])

    def test_configured_pdi_data_if_available(self):
        try:
            root = Path(get_config().libraries.dye_dir) / 'PDI'
            definition = load_qm_truncation('PDI')
            lines = (root / 'gaff2' / 'PDI.mol2').read_text().splitlines()
        except (OSError, RuntimeError):
            self.skipTest('Configured PDI library unavailable')
        atoms, edges, section = {}, [], ''
        for line in lines:
            if line.startswith('@<TRIPOS>'):
                section = line
                continue
            fields = line.split()
            if section == '@<TRIPOS>ATOM' and len(fields) >= 9:
                kind = fields[5].split('.')[0].lower()
                element = {'c': 'C', 'ca': 'C', 'c3': 'C', 'n': 'N', 'o': 'O',
                           'oh': 'O', 'p5': 'P', 'h': 'H', 'hc': 'H', 'ha': 'H', 'ho': 'H'}[kind]
                atoms[int(fields[0])] = Atom(int(fields[0]), fields[1], element, list(map(float, fields[2:5])))
            if section == '@<TRIPOS>BOND' and len(fields) >= 4:
                edges.append((int(fields[1]), int(fields[2])))
        for a, b in edges:
            bond(atoms[a], atoms[b])
        residue = Atoms(atoms.values())
        # The supplied library rule currently names C31; the actual MOL2 bond is C32-P3.
        rules = definition['truncations']
        if rules[0]['cap_atom'] == 'C31':
            with self.assertRaisesRegex(ValueError, 'not bonded'):
                truncate_qm_atoms(residue, definition, ['N1', 'N'])
            rules[0]['cap_atom'] = 'C32'
        retained, caps = truncate_qm_atoms(residue, definition, ['N1', 'N'])
        elements = [x[0] for x in retained] + ['H'] * (len(caps) + 2)
        charges = {'C': 6, 'H': 1, 'N': 7, 'O': 8, 'P': 15}
        self.assertEqual((len(atoms), len(elements), sum(charges[e] for e in elements)), (78, 64, 264))
        for i, name in enumerate(('N1', 'N')):
            attachment = next(atom for atom in residue if atom.name == name)
            external = Atom(100 + i, 'external', 'C', attachment.position + [0, 0, 1], resid=2)
            bond(attachment, external)
        traj = Trajectory.__new__(Trajectory)
        traj.get_attachment_info = lambda residue_id: {'dye': 'PDI', 'amber_residue': 1,
                                                        'attach_atoms': ['N1', 'N']}
        traj.extract_residue = lambda frame, residue_id: residue
        mol = traj.get_truncated_qm_molecule(0, 186, 'PDI', 'H', definition, basis='sto-3g')
        self.assertEqual((mol.natm, mol.charge, mol.spin, mol.nelectron), (64, 0, 0, 264))
        np.testing.assert_allclose(mol.atom_coords(unit='Angstrom')[:58], [x[1] for x in retained])


if __name__ == '__main__':
    unittest.main()
