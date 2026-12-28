"""Unit tests for refitted CY3/CY5 libraries, automatic linker retyping, and audit fixes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest
from unittest.mock import MagicMock, patch

try:
    import pandas as pd
    from pyedna.md.preparation import AmberSetup
    from pyedna.structure.config import ClusterConfig
    from pyedna.structure.attachments.definitions import DyeDefinition
    from pyedna.structure.attachments.dyelink import (
        DyeLinkerConfig,
        _element_from_gaff,
        _element_from_name,
        dye_library_extra_args,
        dye_library_leap,
    )
    HAS_STRUCTURE_DEPS = True
except ImportError:
    HAS_STRUCTURE_DEPS = False


REPO_ROOT = Path(__file__).resolve().parents[1]
DYE_DIR = REPO_ROOT / "examples" / "libraries" / "dye_lib"
LNK_DIR = REPO_ROOT / "examples" / "libraries" / "lnk_lib"


@unittest.skipUnless(HAS_STRUCTURE_DEPS, "MDAnalysis/RDKit/SciPy/pandas not installed")
class TestCy3Cy5Refit(unittest.TestCase):
    def test_element_from_name_handles_one_and_two_letter_elements(self):
        self.assertEqual(_element_from_name("C1"), "C")
        self.assertEqual(_element_from_name("CA1"), "C")
        self.assertEqual(_element_from_name("CD2"), "C")
        self.assertEqual(_element_from_name("C1L"), "C")
        self.assertEqual(_element_from_name("S1E"), "S")
        self.assertEqual(_element_from_name("N1"), "N")
        self.assertEqual(_element_from_name("H12"), "H")
        self.assertEqual(_element_from_name("Cl1"), "Cl")
        self.assertEqual(_element_from_name("CL2"), "Cl")
        self.assertEqual(_element_from_name("Br1"), "Br")
        self.assertEqual(_element_from_name("BR3"), "Br")
        self.assertEqual(_element_from_name("Si1"), "Si")
        self.assertEqual(_element_from_name("Se1"), "Se")
        self.assertEqual(_element_from_name("123"), "")
        self.assertEqual(_element_from_gaff(""), "")
        self.assertEqual(_element_from_gaff("yk"), "")
        self.assertEqual(_element_from_gaff("cl"), "Cl")
        self.assertEqual(_element_from_gaff("br"), "Br")
        self.assertEqual(_element_from_gaff("si"), "Si")
        self.assertEqual(_element_from_gaff("se"), "Se")

    def test_cluster_defaults_include_c3g_and_c5g(self):
        cfg = ClusterConfig()
        major_names = {entry[0] for entry in cfg.major_atoms}
        minor_names = {entry[0] for entry in cfg.minor_atoms}
        self.assertTrue({"CY3", "CY5", "C3G", "C5G"}.issubset(major_names))
        self.assertTrue({"CY3", "CY5", "C3G", "C5G"}.issubset(minor_names))

    def test_refitted_and_stock_dyes_load_with_stock_linkers(self):
        for ff in ("OL24", "OL21", "OL15"):
            for dye, expected_c_type in (("CY3", "yk"), ("CY5", "zk"), ("C3G", None), ("C5G", None)):
                for linker in ("C3", "C6", "DE"):
                    with self.subTest(ff=ff, dye=dye, linker=linker):
                        cfg = DyeLinkerConfig.from_names(
                            dye,
                            linker,
                            dna_forcefield=ff,
                            dye_dir=DYE_DIR,
                            lnk_dir=LNK_DIR,
                        )
                        if expected_c_type is None:
                            self.assertEqual(cfg.linker_type_overrides, ())
                        else:
                            override_map = {
                                (res, resid, atom): atype
                                for res, resid, atom, atype in cfg.linker_type_overrides
                            }
                            self.assertEqual(override_map[(f"{linker}5", 1, "C3")], expected_c_type)
                            self.assertEqual(override_map[(f"{linker}3", 3, "C3")], expected_c_type)
                            self.assertEqual(override_map[(f"{linker}5", 1, "H4")], "hx")
                            self.assertEqual(override_map[(f"{linker}5", 1, "H5")], "hx")
                            self.assertEqual(override_map[(f"{linker}3", 3, "H4")], "hx")
                            self.assertEqual(override_map[(f"{linker}3", 3, "H5")], "hx")

    def test_rejects_incompatible_linker_chemistry_for_refitted_dye(self):
        with TemporaryDirectory() as tmpdir:
            tmp_lnk = Path(tmpdir) / "lnk_lib"
            shutil.copytree(LNK_DIR / "C3", tmp_lnk / "C3")
            shutil.copytree(LNK_DIR / "connect", tmp_lnk / "connect")
            mol2_path = tmp_lnk / "C3" / "gaff2" / "OL24" / "C33.mol2"
            # Change connecting carbon C3 from c3 to c2 (non-CH2 chemistry)
            mol2_path.write_text(mol2_path.read_text().replace(" c3 ", " c2 ", 1))

            with self.assertRaises(ValueError):
                DyeLinkerConfig.from_names(
                    "CY3",
                    "C3",
                    dna_forcefield="OL24",
                    dye_dir=DYE_DIR,
                    lnk_dir=tmp_lnk,
                )

    def test_rejects_custom_non_gaff_linker_on_stock_dye(self):
        with TemporaryDirectory() as tmpdir:
            tmp_lnk = Path(tmpdir) / "lnk_lib"
            shutil.copytree(LNK_DIR / "C3", tmp_lnk / "C3")
            shutil.copytree(LNK_DIR / "connect", tmp_lnk / "connect")
            mol2_path = tmp_lnk / "C3" / "gaff2" / "OL24" / "C33.mol2"
            mol2_path.write_text(mol2_path.read_text().replace(" c3 ", " yk ", 1))

            with self.assertRaises(ValueError):
                DyeLinkerConfig.from_names(
                    "C3G",
                    "C3",
                    dna_forcefield="OL24",
                    dye_dir=DYE_DIR,
                    lnk_dir=tmp_lnk,
                )

    def test_dye_library_leap_and_atc_helpers(self):
        cy3_mol2 = DYE_DIR / "CY3" / "gaff2" / "CY3.mol2"
        c3g_mol2 = DYE_DIR / "C3G" / "gaff2" / "C3G.mol2"
        self.assertIn("addAtomTypes", dye_library_leap(cy3_mol2))
        self.assertEqual(dye_library_leap(c3g_mol2), "")
        args = dye_library_extra_args(cy3_mol2)
        self.assertEqual(len(args), 2)
        self.assertEqual(args[0], "-atc")
        self.assertTrue(args[1].endswith("CY3.atc"))
        self.assertEqual(dye_library_extra_args(c3g_mol2), [])

    def test_from_generated_loads_refitted_dye_frcmod_last_and_keeps_overrides(self):
        cfg = DyeLinkerConfig.from_names(
            "CY3", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        with TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            (work / "CY3_C3_linked.mol2").write_text("@<TRIPOS>MOLECULE\n")
            (work / "CY3_C3_linked.frcmod").write_text("remark\n")
            defn = DyeDefinition.from_generated("CY3_C3", cfg, work)
            self.assertEqual(defn.frcmods[0].name, "CY3_C3_linked.frcmod")
            self.assertEqual(defn.frcmods[-1].name, "CY3.frcmod")
            self.assertEqual(len(defn.linker_type_overrides), 6)

    def test_build_linked_frcmod_passes_gaff2_dat_and_atc(self):
        cfg = DyeLinkerConfig.from_names(
            "CY3", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        with TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            mol2 = work / "linked.mol2"
            mol2.write_text("@<TRIPOS>MOLECULE\n")
            out_frcmod = work / "linked.frcmod"

            def fake_run(cmd, **kwargs):
                out_frcmod.write_text("remark\n")
                res = MagicMock()
                res.returncode = 0
                res.stdout = ""
                res.stderr = ""
                return res

            with (
                patch("pyedna.structure.attachments.dyelink.validate_mol2_geometry"),
                patch("pyedna.structure.attachments.dyelink.amber_executable", return_value=Path("/fake/parmchk2")),
                patch("pyedna.structure.attachments.dyelink.amber_data_path", return_value=Path("/fake/gaff2.dat")),
                patch("pyedna.structure.attachments.dyelink.amber_environment", return_value={}),
                patch("pyedna.structure.attachments.dyelink.subprocess.run", side_effect=fake_run) as mock_run,
            ):
                cfg.build_linked_frcmod(mol2, output_file=out_frcmod, workdir=work)
                cmd = mock_run.call_args[0][0]
                self.assertEqual(cmd[cmd.index("-s") + 1], "2")
                self.assertEqual(cmd[cmd.index("-p") + 1], "/fake/gaff2.dat")
                self.assertTrue(cmd[cmd.index("-atc") + 1].endswith("CY3.atc"))

            stock_cfg = DyeLinkerConfig.from_names(
                "C3G", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
            )
            with (
                patch("pyedna.structure.attachments.dyelink.validate_mol2_geometry"),
                patch("pyedna.structure.attachments.dyelink.amber_executable", return_value=Path("/fake/parmchk2")),
                patch("pyedna.structure.attachments.dyelink.amber_data_path", return_value=Path("/fake/gaff2.dat")),
                patch("pyedna.structure.attachments.dyelink.amber_environment", return_value={}),
                patch("pyedna.structure.attachments.dyelink.subprocess.run", side_effect=fake_run) as mock_run,
            ):
                stock_cfg.build_linked_frcmod(mol2, output_file=out_frcmod, workdir=work)
                cmd = mock_run.call_args[0][0]
                self.assertEqual(cmd[cmd.index("-s") + 1], "2")
                self.assertEqual(cmd[cmd.index("-p") + 1], "/fake/gaff2.dat")
                self.assertNotIn("-atc", cmd)

    def test_write_tleap_input_emits_leap_and_linker_retyping(self):
        cfg = DyeLinkerConfig.from_names(
            "CY3", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        with TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            assembled = work / "assembled.pdb"
            assembled.write_text("END\n")
            out = cfg.write_tleap_input(
                assembled,
                output_file=work / "tleap_dyelnk.in",
                mol2_output=work / "linked.mol2",
            )
            text = out.read_text()
            self.assertIn("addAtomTypes", text)
            self.assertIn("set C35.1.C3 type yk", text)
            self.assertIn("set C33.1.C3 type yk", text)
            self.assertIn("set C35.1.H4 type hx", text)
            self.assertLess(text.index("source leaprc.gaff2"), text.index("addAtomTypes"))
            self.assertLess(text.index("addAtomTypes"), text.index("loadAmberParams"))
            self.assertLess(text.index("C33 = loadMol2"), text.index("set C33.1.C3 type yk"))
            self.assertLess(text.index("set C33.1.C3 type yk"), text.index("dyelnk = loadPdb"))

    def test_amber_setup_multi_dye_shared_c3_linker_deduplicates_and_retypes_per_resid(self):
        cy3_cfg = DyeLinkerConfig.from_names(
            "CY3", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        cy5_cfg = DyeLinkerConfig.from_names(
            "CY5", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        c3g_cfg = DyeLinkerConfig.from_names(
            "C3G", "C3", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        with TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            for name in ("CY3_C3", "CY5_C3", "C3G_C3"):
                (work / f"{name}_linked.mol2").write_text("@<TRIPOS>MOLECULE\n")
                (work / f"{name}_linked.frcmod").write_text("remark\n")
            pdb = work / "in.pdb"
            pdb.write_text("END\n")

            setup = AmberSetup(
                input_pdb=pdb,
                output_name="multi_dye",
                workdir=work,
                dna_forcefield="OL24",
                dye_dir=DYE_DIR,
                lnk_dir=LNK_DIR,
            )
            setup.amber_pdb = pdb
            setup.dye_definitions = {
                "CY3_C3": DyeDefinition.from_generated("CY3_C3", cy3_cfg, work),
                "CY5_C3": DyeDefinition.from_generated("CY5_C3", cy5_cfg, work),
                "C3G_C3": DyeDefinition.from_generated("C3G_C3", c3g_cfg, work),
            }
            setup.bonds = pd.DataFrame(
                [
                    # CY3_C3_1: linker5=resid 10, dye=11, linker3=12
                    {"resid1": 10, "resname1": "C35", "original_resid1": 1, "atom1": "C3", "source1": "CY3_C3_1",
                     "resid2": 11, "resname2": "CY3", "original_resid2": 2, "atom2": "N2", "source2": "CY3_C3_1"},
                    {"resid1": 11, "resname1": "CY3", "original_resid1": 2, "atom1": "N1", "source1": "CY3_C3_1",
                     "resid2": 12, "resname2": "C33", "original_resid2": 3, "atom2": "C3", "source2": "CY3_C3_1"},
                    # CY5_C3_1: linker5=resid 20, dye=21, linker3=22
                    {"resid1": 20, "resname1": "C35", "original_resid1": 1, "atom1": "C3", "source1": "CY5_C3_1",
                     "resid2": 21, "resname2": "CY5", "original_resid2": 2, "atom2": "N2", "source2": "CY5_C3_1"},
                    {"resid1": 21, "resname1": "CY5", "original_resid1": 2, "atom1": "N1", "source1": "CY5_C3_1",
                     "resid2": 22, "resname2": "C33", "original_resid2": 3, "atom2": "C3", "source2": "CY5_C3_1"},
                    # C3G_C3_1: linker5=resid 30, dye=31, linker3=32 (stock, no overrides)
                    {"resid1": 30, "resname1": "C35", "original_resid1": 1, "atom1": "C3", "source1": "C3G_C3_1",
                     "resid2": 31, "resname2": "C3G", "original_resid2": 2, "atom2": "N2", "source2": "C3G_C3_1"},
                    {"resid1": 31, "resname1": "C3G", "original_resid1": 2, "atom1": "N1", "source1": "C3G_C3_1",
                     "resid2": 32, "resname2": "C33", "original_resid2": 3, "atom2": "C3", "source2": "C3G_C3_1"},
                ]
            )

            tleap_file = setup._write_tleap_input()
            text = tleap_file.read_text()

            # Shared C35 / C33 templates loaded only once each
            self.assertEqual(text.count("C35 = loadMol2"), 1)
            self.assertEqual(text.count("C33 = loadMol2"), 1)

            # Custom dye frcmods loaded AFTER all linked frcmods
            self.assertLess(text.index("CY5_C3_linked.frcmod"), text.index("CY3.frcmod"))
            self.assertLess(text.index("CY5_C3_linked.frcmod"), text.index("CY5.frcmod"))

            # No template-global C33/C35 retyping before loadPdb
            self.assertNotIn("set C33.1.", text)
            self.assertNotIn("set C35.1.", text)

            # Per-residue retyping emitted AFTER loadPdb and BEFORE bond
            load_pdb_pos = text.index("mol = loadPdb")
            first_bond_pos = text.index("bond mol.")
            for cmd in (
                "set mol.10.C3 type yk",
                "set mol.12.C3 type yk",
                "set mol.10.H4 type hx",
                "set mol.20.C3 type zk",
                "set mol.22.C3 type zk",
                "set mol.20.H4 type hx",
            ):
                pos = text.index(cmd)
                self.assertGreater(pos, load_pdb_pos)
                self.assertLess(pos, first_bond_pos)

            # Stock C3G linkers (resids 30, 32) remain untouched
            self.assertNotIn("set mol.30.", text)
            self.assertNotIn("set mol.32.", text)


if __name__ == "__main__":
    unittest.main()
