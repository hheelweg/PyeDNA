"""Unit tests for refitted CY3/CY5 libraries, custom .atc/.leap support, and audit fixes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

try:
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


@unittest.skipUnless(HAS_STRUCTURE_DEPS, "MDAnalysis/RDKit/SciPy not installed")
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

    def test_valid_dye_linker_pairings_load(self):
        for ff in ("OL24", "OL21", "OL15"):
            for dye, linker in (("CY3", "CK"), ("CY5", "ZK"), ("C3G", "C3"), ("C5G", "DE")):
                with self.subTest(ff=ff, dye=dye, linker=linker):
                    cfg = DyeLinkerConfig.from_names(
                        dye,
                        linker,
                        dna_forcefield=ff,
                        dye_dir=DYE_DIR,
                        lnk_dir=LNK_DIR,
                    )
                    self.assertEqual(cfg.dye, dye)
                    self.assertEqual(cfg.linker, linker)

    def test_refitted_dye_rejects_mismatched_linker(self):
        for dye, bad_linker in (
            ("CY3", "C3"),
            ("CY3", "DE"),
            ("CY3", "ZK"),
            ("CY5", "C3"),
            ("CY5", "DE"),
            ("CY5", "CK"),
            ("C3G", "CK"),
            ("C3G", "ZK"),
            ("C5G", "CK"),
            ("C5G", "ZK"),
        ):
            with self.subTest(dye=dye, linker=bad_linker):
                with self.assertRaises(ValueError):
                    DyeLinkerConfig.from_names(
                        dye,
                        bad_linker,
                        dna_forcefield="OL24",
                        dye_dir=DYE_DIR,
                        lnk_dir=LNK_DIR,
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

    def test_from_generated_loads_refitted_dye_frcmod_last(self):
        cfg = DyeLinkerConfig.from_names(
            "CY3", "CK", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
        )
        with TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            (work / "CY3_CK_linked.mol2").write_text("@<TRIPOS>MOLECULE\n")
            (work / "CY3_CK_linked.frcmod").write_text("remark\n")
            defn = DyeDefinition.from_generated("CY3_CK", cfg, work)
            self.assertEqual(defn.frcmods[0].name, "CY3_CK_linked.frcmod")
            self.assertEqual(defn.frcmods[-1].name, "CY3.frcmod")

    def test_build_linked_frcmod_passes_gaff2_dat_and_atc(self):
        cfg = DyeLinkerConfig.from_names(
            "CY3", "CK", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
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
                self.assertIn("-s", cmd)
                self.assertEqual(cmd[cmd.index("-s") + 1], "2")
                self.assertIn("-p", cmd)
                self.assertEqual(cmd[cmd.index("-p") + 1], "/fake/gaff2.dat")
                self.assertIn("-atc", cmd)
                self.assertTrue(cmd[cmd.index("-atc") + 1].endswith("CY3.atc"))

            # Stock dye should pass gaff2.dat without -atc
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

    def test_write_tleap_input_emits_leap_before_loadamberparams(self):
        cfg = DyeLinkerConfig.from_names(
            "CY3", "CK", dna_forcefield="OL24", dye_dir=DYE_DIR, lnk_dir=LNK_DIR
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
            self.assertLess(text.index("source leaprc.gaff2"), text.index("addAtomTypes"))
            self.assertLess(text.index("addAtomTypes"), text.index("loadAmberParams"))


if __name__ == "__main__":
    unittest.main()
