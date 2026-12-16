import unittest
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np

from pyedna.analysis.quantum.jobs import _validate_fragment_outputs, _tddft_output_flags
from pyedna.analysis.quantum.pyscf import do_orbital_participation_analysis, do_tddft_cpu, do_tddft_gpu
from pyedna.trajectory.structure import build_group_fragments


class Molecule:
    def __init__(self, atom_ids):
        self.atom_ids = atom_ids
        self.natm = max(atom_ids) + 1
        self.nao = len(atom_ids)
        self.spin = 0

    def ao_labels(self, fmt=None):
        return [(atom,) for atom in self.atom_ids]


class OPATests(unittest.TestCase):
    def calculate(self, tdm, fragments, atom_ids=None, overlap=None):
        atom_ids = list(range(len(tdm))) if atom_ids is None else atom_ids
        mol = Molecule(atom_ids)
        mf = SimpleNamespace(get_ovlp=lambda: np.eye(mol.nao) if overlap is None else overlap)
        return do_orbital_participation_analysis(mol, mf, [tdm], fragments)[0]

    def test_coherent_frenkel_ct_mixtures_and_rotations(self):
        # AO order: hole A, hole B, electron A, electron B.
        occ = np.eye(4)[:, :2]
        virt = np.eye(4)[:, 2:]
        fragments = [[0, 2], [1, 3]]
        frenkel = np.diag([1., 1.]) / np.sqrt(2)
        ct = np.array([[0., 1.], [1., 0.]]) / np.sqrt(2)
        for x, expected in [(frenkel, [[.5, 0], [0, .5]]),
                            (ct, [[0, .5], [.5, 0]]),
                            (np.sqrt(.7) * frenkel + np.sqrt(.3) * ct,
                             [[.35, .15], [.15, .35]])]:
            tdm = occ @ x @ virt.T
            np.testing.assert_allclose(self.calculate(tdm, fragments), expected, atol=1e-14)
            rotation = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
            rotated_tdm = (occ @ rotation) @ (rotation.T @ x @ rotation) @ (virt @ rotation).T
            np.testing.assert_allclose(self.calculate(rotated_tdm, fragments), expected, atol=1e-14)
        local = np.zeros((4, 4)); local[0, 2] = 1
        np.testing.assert_allclose(self.calculate(local, fragments), [[1, 0], [0, 0]])
        pure_ct = np.zeros((4, 4)); pure_ct[0, 3] = 1
        np.testing.assert_allclose(self.calculate(pure_ct, fragments), [[0, 1], [0, 0]])

    def test_multiple_fragments_overlap_and_validation(self):
        for n in (2, 3, 4):
            tdm = np.arange(1., n*n+1).reshape(n, n)
            matrix = self.calculate(tdm, [[i] for i in range(n)])
            np.testing.assert_allclose(matrix, tdm**2 / np.sum(tdm**2))
            self.assertAlmostEqual(matrix.sum(), 1)
            self.assertTrue(np.all(matrix >= 0))
        overlap = np.array([[1., .2], [.2, 1.]])
        eig, vec = np.linalg.eigh(overlap)
        root = (vec * np.sqrt(eig)) @ vec.T
        tdm = np.array([[1., 2.], [3., 4.]])
        transformed = root @ tdm @ root
        np.testing.assert_allclose(self.calculate(tdm, [[0], [1]], overlap=overlap),
                                   transformed**2 / np.sum(transformed**2))
        for fragments in ([[0], [0, 1]], [[0]], [[0], [2]], [[], [0, 1]]):
            with self.subTest(fragments=fragments), self.assertRaises(ValueError):
                self.calculate(tdm, fragments)
        for invalid in (np.zeros((2, 2)), np.diag([1., 1e-12])):
            with self.assertRaises(ValueError):
                self.calculate(tdm, [[0], [1]], overlap=invalid)
        with self.assertRaisesRegex(ValueError, 'zero'):
            self.calculate(np.zeros((2, 2)), [[0], [1]])

    def test_qm_fragment_indices_and_guards(self):
        molecules = {1: SimpleNamespace(natm=2), 2: SimpleNamespace(natm=3)}
        config = {'groups': [{'name': 'dimer', 'attachments': [1, 2]}]}
        fragments = build_group_fragments(config, molecules)['dimer']
        indices = [fragment.atom_indices for fragment in fragments]
        self.assertEqual(indices, [[0, 1], [2, 3, 4]])
        tdm = np.zeros((5, 5)); tdm[1, 4] = 1
        np.testing.assert_allclose(self.calculate(tdm, indices), [[0, 1], [0, 0]])
        payload = {'spin': 0, 'fragments': [{'atom_indices': x} for x in indices]}
        for setting in ({'tda': False}, {'singlet': False}, {'spin': 2}):
            with self.assertRaisesRegex(ValueError, 'restricted singlet'):
                _validate_fragment_outputs({'group': 'dimer', 'outputs': ['opa'], **setting}, payload)

    def test_cpu_gpu_reuse_tdm_without_saving_it(self):
        mol = Molecule([0, 1])
        class Solver:
            singlet = True
            e = np.array([1.])
            xy = [(np.array([[1. / np.sqrt(2)]]), 0)]
            def run(self, nstates): return self
            def transition_dipole(self): return np.array([[1., 0., 0.]])
            def transition_quadrupole(self): return np.zeros((1, 3, 3))
        mf = SimpleNamespace(mo_occ=np.array([2., 0.]), get_ovlp=lambda: np.eye(2),
                             TDA=lambda: Solver())
        occ = np.array([[1.], [0.]])
        virt = np.array([[0.], [1.]])
        flags = _tddft_output_flags(['opa'])
        cpu = do_tddft_cpu(mol, mf, occ, virt, flags, fragments=[[0], [1]], TDA=True)
        class GPUArray(np.ndarray):
            def get(self): return np.asarray(self)
        fake_cupy = SimpleNamespace(sqrt=np.sqrt, asarray=lambda x: np.asarray(x).view(GPUArray))
        with patch.dict(sys.modules, {'cupy': fake_cupy}), \
             patch('pyedna.analysis.quantum.pyscf.require_gpu4pyscf'):
            gpu = do_tddft_gpu(mol, mf, occ, virt, flags, fragments=[[0], [1]], TDA=True)
        self.assertNotIn('tdm', cpu)
        self.assertNotIn('tdm', gpu)
        np.testing.assert_allclose(cpu['OPA'][0], [[0, 1], [0, 0]])
        np.testing.assert_allclose(gpu['OPA'][0], cpu['OPA'][0])
        with self.assertRaisesRegex(ValueError, 'restricted singlet'):
            do_tddft_cpu(mol, mf, occ, virt, flags, fragments=[[0], [1]], TDA=False)
        with self.assertRaisesRegex(ValueError, 'restricted singlet'):
            do_tddft_cpu(mol, mf, occ, virt, flags, fragments=[[0], [1]], TDA=True, singlet=False)
        mf.TDA = lambda: SimpleNamespace(singlet=False)
        with self.assertRaisesRegex(ValueError, 'singlet TDA solver'):
            do_tddft_cpu(mol, mf, occ, virt, flags, fragments=[[0], [1]], TDA=True)


if __name__ == '__main__':
    unittest.main()
