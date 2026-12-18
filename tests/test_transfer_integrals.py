import unittest
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyscf import gto
from scipy.linalg import eigh

from pyedna.analysis.config import validate_analysis_config
from pyedna.analysis.interactions import run_quantum_interactions, summarize_interaction_result
from pyedna.analysis.io import AnalysisJsonlWriter, create_analysis_run, load_analysis_run, quantum_result_record
from pyedna.analysis.quantum.jobs import _run_quantum_payload, run_quantum_jobs
from pyedna.analysis.quantum.pyscf import do_dft_cpu
from pyedna.analysis.quantum.transfer import (capture_transfer_data, evaluate_transfer,
                                               projected_transfer_integral, parse_orbital_selector)
from pyedna.analysis.serialization import build_result_schemas, family_row
from pyedna.analysis.units import HARTREE_TO_EV
from pyedna.trajectory.structure import Fragment


class FakeBackend:
    def run_dft(self, atoms, molecule_id, settings):
        mol = gto.M(atom=atoms, basis='sto-3g', charge=0, spin=0, verbose=0)
        n = mol.nao
        fock = np.eye(n) + .1 * (np.ones((n, n)) - np.eye(n))
        mf = SimpleNamespace(converged=True, e_tot=-float(n), mo_energy=np.arange(n, dtype=float),
                             mo_occ=np.array([2.] * (n // 2) + [0.] * (n // 2)), mo_coeff=np.eye(n),
                             make_rdm1=lambda: np.eye(n), get_fock=lambda *args: fock,
                             get_ovlp=lambda: np.eye(n))
        return SimpleNamespace(molecule=mol, mean_field=mf, occupied_orbitals=None,
                               virtual_orbitals=None, orbital_energies=mf.mo_energy)

    def capture_transfer_data(self, dft_result, selectors, reference, fragments):
        return capture_transfer_data(dft_result, selectors, reference, fragments)


def config():
    return {
        'trajectory': {'run_directory': '.', 'topology_file': 'a', 'trajectory_file': 'b', 'frame_interval': [0, 0]},
        'attachments': [{'dye': 'D', 'residue': 1}, {'dye': 'D', 'residue': 2}],
        'groups': [{'name': 'A', 'attachments': [1]}, {'name': 'B', 'attachments': [2]},
                   {'name': 'AB', 'attachments': [2, 1]}],
        'quantum': [{'group': name, 'method': 'dft', 'outputs': ['ground_state_energy',
                     'orbital_energies', 'orbital_occupations']} for name in ['A', 'B', 'AB']],
        'quantum_interactions': [{'type': 'transfer_integrals', 'groups': ['A', 'B'],
                                  'reference_group': 'AB', 'method': 'fock',
                                  'orbital_pairs': [['HOMO', 'HOMO'], ['LUMO', 'LUMO']]}],
        'analysis': {'units': {'energy': 'eV', 'coupling': 'eV', 'distance': 'angstrom'}},
    }


class TransferTests(unittest.TestCase):
    def test_lowdin_expression_shift_exchange_and_sign(self):
        for s in (0., .23):
            overlap = np.array([[1., s], [s, 1.]])
            fock = np.array([[-.5, .08], [.08, -.2]])
            coeff = np.eye(2)
            _, f, t, _ = projected_transfer_integral(fock, overlap, coeff)
            expected = (f[0, 1] - .5 * (f[0, 0] + f[1, 1]) * s) / (1 - s*s)
            self.assertAlmostEqual(t, expected)
            self.assertAlmostEqual(projected_transfer_integral(fock + 4 * overlap, overlap, coeff)[2], t)
            self.assertAlmostEqual(projected_transfer_integral(fock, overlap, coeff[:, ::-1])[2], t)
            self.assertAlmostEqual(projected_transfer_integral(fock, overlap, coeff * [1, -1])[2], -t)
        with self.assertRaisesRegex(ValueError, 'singular'):
            projected_transfer_integral(np.eye(2), np.ones((2, 2)), np.eye(2))
        overlap = np.array([[1., .2], [.2, 1.]])
        fock = np.array([[-.5, .1], [.1, -.5]])
        splitting = np.diff(eigh(fock, overlap, eigvals_only=True))[0]
        self.assertAlmostEqual(abs(projected_transfer_integral(fock, overlap, np.eye(2))[2]), splitting / 2)
        for selector in ('HOMO-1', 'LUMO+2', 'homo', 'LUMO'):
            parse_orbital_selector(selector)
        for selector in ('HOMO+1', 'LUMO-1', 'LUMO+0'):
            with self.assertRaises(ValueError):
                parse_orbital_selector(selector)

    def test_reordered_reference_mapping(self):
        # Two H2 fragments in reversed reference order; no SCF is performed.
        a = gto.M(atom='H 0 0 0; H 0 0 0.7', basis='sto-3g', verbose=0)
        b = gto.M(atom='H 5 0 0; H 5 0 0.7', basis='sto-3g', verbose=0)
        ref = gto.M(atom='H 5 0 0.7; H 5 0 0; H 0 0 0.7; H 0 0 0', basis='sto-3g', verbose=0)
        def capture(mol, fragments, is_ref=False):
            n = mol.nao
            mf = SimpleNamespace(converged=True, mo_energy=np.arange(n), mo_occ=np.array([2., 0.] if n == 2 else [2., 2., 0., 0.]),
                                 mo_coeff=np.eye(n), make_rdm1=lambda: np.eye(n),
                                 get_fock=lambda *args: np.arange(n*n, dtype=float).reshape(n, n) + np.arange(n*n, dtype=float).reshape(n, n).T,
                                 get_ovlp=lambda: np.eye(n))
            return capture_transfer_data(SimpleNamespace(molecule=mol, mean_field=mf),
                                         [] if is_ref else ['HOMO', 'LUMO'], is_ref, fragments)
        aa = capture(a, [{'residue': 1, 'atom_indices': [0, 1]}])
        bb = capture(b, [{'residue': 2, 'atom_indices': [0, 1]}])
        rr = capture(ref, [{'residue': 2, 'atom_indices': [0, 1]}, {'residue': 1, 'atom_indices': [2, 3]}], True)
        s, fock, value, projected_overlap = evaluate_transfer(aa, bb, rr, ['HOMO', 'HOMO'])
        np.testing.assert_allclose(projected_overlap, np.eye(2))
        self.assertEqual(s, 0.)
        self.assertEqual(value, rr['fock'][3, 1])
        self.assertEqual(fock[0, 0], rr['fock'][3, 3])
        aa['atoms'][0]['coordinates'][0] += 0.1
        with self.assertRaisesRegex(ValueError, 'geometry or AO basis'):
            evaluate_transfer(aa, bb, rr, ['HOMO', 'HOMO'])

    def test_gpu_array_conversion_and_fock_reuse(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.7', basis='sto-3g', verbose=0)
        class DeviceArray:
            def __init__(self, value):
                self.value = np.asarray(value)
                self.shape, self.dtype = self.value.shape, self.value.dtype
            def get(self): return self.value
            def __getitem__(self, item): return DeviceArray(self.value[item])
        density = object()
        calls = []
        def get_fock(*args):
            calls.append(args)
            return DeviceArray([[2., .3], [.3, 3.]])
        mf = SimpleNamespace(converged=True, mo_energy=DeviceArray([-.5, .2]),
                             mo_occ=DeviceArray([2., 0.]), mo_coeff=DeviceArray(np.eye(2)),
                             make_rdm1=lambda: density, get_fock=get_fock,
                             get_ovlp=lambda: DeviceArray(np.eye(2)))
        data = capture_transfer_data(SimpleNamespace(molecule=mol, mean_field=mf),
                                     ['HOMO'], True, [{'residue': 1, 'atom_indices': [0, 1]}])
        self.assertEqual(calls, [(None, None, None, density)])
        np.testing.assert_allclose(data['fock'], [[2., .3], [.3, 3.]])
        np.testing.assert_allclose(data['orbitals']['HOMO'], [1., 0.])
        mf.converged = False
        with self.assertRaisesRegex(ValueError, 'converged'):
            capture_transfer_data(SimpleNamespace(molecule=mol, mean_field=mf), [], True, [])

    def test_existing_coupling_dispatch(self):
        cfg = {'quantum_interactions': [{'type': 'coupling', 'method': 'tdm',
                                        'groups': ['A', 'B'], 'state_pairs': [[0, 0]]}]}
        def result(group):
            return SimpleNamespace(group=group, frame=0, tddft={'tdm': [np.eye(1)]})
        with patch('pyedna.analysis.interactions._rebuild_mol', return_value=object()), \
             patch('pyedna.analysis.quantum.couplings.tdm_coupling',
                   return_value={'coupling cJ': 1., 'coupling cK': .2, 'coupling V_C': 1.8}):
            values = run_quantum_interactions(cfg, [result('A'), result('B')])
        self.assertEqual(values[0].values['coupling V_C'], 1.8)

    def test_open_shell_cpu_dft_orbital_arrays(self):
        class MeanField:
            def __init__(self):
                self.mo_coeff = np.array([np.eye(2), np.eye(2)])
                self.mo_occ = np.array([[1., 1.], [1., 0.]])
                self.mo_energy = np.array([[-.5, -.2], [-.4, .2]])
                self.with_solvent = SimpleNamespace(method=None)
            def PCM(self): return self
            def kernel(self): pass
        mf = MeanField()
        with patch('pyedna.analysis.quantum.pyscf.gto.M', return_value=SimpleNamespace(verbose=0)), \
             patch('pyedna.analysis.quantum.pyscf.dft.UKS', return_value=mf):
            _, _, occ, virt, energies = do_dft_cpu([], 'open_shell', spin=1)
        self.assertEqual([x.shape[1] for x in occ], [2, 1])
        self.assertEqual([x.shape[1] for x in virt], [0, 1])
        np.testing.assert_array_equal(energies, mf.mo_energy)

    def test_config_serialization_and_interaction(self):
        cfg = validate_analysis_config(config()).data
        self.assertEqual(cfg['quantum'][0]['_transfer_orbitals'], ['HOMO', 'LUMO'])
        self.assertTrue(cfg['quantum'][2]['_transfer_reference'])
        schemas = build_result_schemas(cfg)
        for method in ('dft', 'tddft'):
            mol = SimpleNamespace(natm=2, charge=0, spin=0)
            mf = SimpleNamespace(converged=True, e_tot=-2., mo_energy=np.array([-.4, .2]), mo_occ=np.array([2., 0.]))
            dft = SimpleNamespace(molecule=mol, mean_field=mf, occupied_orbitals=None,
                                  virtual_orbitals=None, orbital_energies=mf.mo_energy)
            class Backend:
                def __init__(self): self.calls = []
                def run_dft(self, *args, **kwargs): self.calls.append('dft'); return dft
                def run_tddft(self, *args, **kwargs): self.calls.append('tddft'); return {'exc': [1.]}
            backend = Backend()
            job = {'group': 'A', 'method': method, 'outputs': ['ground_state_energy', 'orbital_energies', 'orbital_occupations'],
                   '_write_outputs': ['ground_state_energy', 'orbital_energies', 'orbital_occupations']}
            payload = {'atoms': [('H', (0, 0, 0)), ('H', (0, 0, .7))], 'charge': 0, 'spin': 0}
            with patch('pyedna.analysis.quantum.jobs.get_quantum_backend', return_value=backend):
                result = _run_quantum_payload(job, payload, 0, worker=True)
            self.assertEqual(backend.calls, ['dft'] + (['tddft'] if method == 'tddft' else []))
            row = family_row('quantum', schemas['quantum'].to_manifest(), 0, [result], cfg['analysis']['units'])
            self.assertAlmostEqual(row[1], -2. * HARTREE_TO_EV)
            self.assertAlmostEqual(row[2][0], -.4 * HARTREE_TO_EV)
            self.assertEqual(row[3], [2., 0.])
            self.assertEqual(quantum_result_record(result)['ground_state']['orbital_occupations'], [2., 0.])
        results = [SimpleNamespace(group=name, frame=0, transfer_data={'name': name},
                                   dft_settings={'basis': 'x', 'xc': 'x', 'density_fit': False}) for name in ['A', 'B', 'AB']]
        with patch('pyedna.analysis.quantum.transfer.evaluate_transfer', return_value=(.1, np.eye(2), .2, np.eye(2))):
            interactions = run_quantum_interactions(cfg, results)
        self.assertIn('projected_fock=[[1.0, 0.0], [0.0, 1.0]]', summarize_interaction_result(interactions[0]))
        row = family_row('quantum_interactions', schemas['quantum_interactions'].to_manifest(), 0,
                         interactions, cfg['analysis']['units'])
        self.assertEqual(row[1], .1)
        self.assertAlmostEqual(row[2][0][0], HARTREE_TO_EV)
        self.assertAlmostEqual(row[3], .2 * HARTREE_TO_EV)
        self.assertEqual(len(row), 9)
        with tempfile.TemporaryDirectory() as directory:
            cfg['analysis'].update({'output_root': directory, 'name': 'run'})
            run = create_analysis_run(cfg)
            with AnalysisJsonlWriter(run, schemas) as writer:
                writer.write_frame(0, quantum=[result], quantum_interactions=interactions)
            loaded = load_analysis_run(run.directory)
            self.assertAlmostEqual(loaded.quantum[0]['A.ground_state_energy'], -2 * HARTREE_TO_EV)
            self.assertAlmostEqual(loaded.quantum_interactions[0]['A.B.AB.orbitals_HOMO_HOMO.transfer_integral'],
                                   .2 * HARTREE_TO_EV)
            manifest = json.loads(run.manifest_file.read_text())
            self.assertEqual(manifest['metadata']['quantum_interactions'][0]['reference_group'], 'AB')
            self.assertEqual(manifest['schemas']['quantum_interactions']['columns'][2]['units'], 'eV')
        bad = config(); bad['groups'][1]['attachments'] = [1]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            validate_analysis_config(bad)

    def test_serial_and_parallel_reuse_worker_data(self):
        cfg = validate_analysis_config(config()).data
        atoms_a = 'H 0 0 0; H 0 0 0.7'
        atoms_b = 'H 5 0 0; H 5 0 0.7'
        groups = {'A': gto.M(atom=atoms_a, basis='sto-3g', verbose=0),
                  'B': gto.M(atom=atoms_b, basis='sto-3g', verbose=0),
                  'AB': gto.M(atom=atoms_b + ';' + atoms_a, basis='sto-3g', verbose=0)}
        fragments = {'A': [Fragment('1', 1, [0, 1])], 'B': [Fragment('2', 2, [0, 1])],
                     'AB': [Fragment('2', 2, [0, 1]), Fragment('1', 1, [2, 3])]}
        resources = SimpleNamespace(has_gpu=False, num_cpus=2)
        with patch('pyedna.analysis.quantum.jobs.get_quantum_backend', return_value=FakeBackend()):
            serial = run_quantum_jobs(cfg, groups, 0, group_fragments=fragments, resources=resources)
            cfg['quantum_scheduler'] = {'parallel': True, 'max_workers': 2, 'device': 'cpu'}
            parallel = run_quantum_jobs(cfg, groups, 0, group_fragments=fragments, resources=resources)
        self.assertTrue(all(result.mean_field is None for result in parallel))
        serial_values = run_quantum_interactions(cfg, serial)
        parallel_values = run_quantum_interactions(cfg, parallel)
        for a, b in zip(serial_values, parallel_values):
            np.testing.assert_allclose(a.values['projected_fock'], b.values['projected_fock'])
            self.assertAlmostEqual(a.values['transfer_integral'], b.values['transfer_integral'])


if __name__ == '__main__':
    unittest.main()
