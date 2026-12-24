"""Unit tests for DNA force-field defaults, normalization, and library resolution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pyedna import config as pyedna_config
from pyedna.components.linker import ChargeRestraints, LinkerDefinition
from pyedna.md.config import AmberPreparationConfig

try:
    from pyedna.structure.config import AmberConfig
    from pyedna.structure.attachments.dyelink import (
        DyeLinkerConfig,
        forcefield_id,
        resolve_connect_frcmod,
        tleap_source,
    )
    HAS_DYELINK_DEPS = True
except ImportError:
    HAS_DYELINK_DEPS = False

try:
    from rdkit import Chem  # noqa: F401
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_LNK_DIR = REPO_ROOT / "examples" / "libraries" / "lnk_lib"

SAMPLE_DA_LIB = """!!index array str
 "DA"
!entry.DA.unit.atoms table  str name  str type  int typex  int resx  int flags  int seq  int elmnt  dbl chg
 "P" "P" 0 1 131072 1 15 1.165900
 "OP1" "O2" 0 1 131072 2 8 -0.776100
 "OP2" "O2" 0 1 131072 3 8 -0.776100
 "O5'" "OS" 0 1 131072 4 8 -0.495400
 "C5'" "CJ" 0 1 131072 5 6 -0.006900
 "H5'" "H1" 0 1 131072 6 1 0.075400
 "O3'" "OS" 0 1 131072 32 8 -0.523200
!entry.DA.unit.atomspertinfo table  str pname  str ptype  int ptypex  int pelmnt  dbl pchg
"""


class TestDNAForceFields(unittest.TestCase):
    def test_defaults_are_ol24(self):
        self.assertEqual(pyedna_config.DEFAULT_DNA_FORCEFIELD, "OL24")
        self.assertEqual(AmberPreparationConfig().dna_forcefield, "OL24")
        if HAS_DYELINK_DEPS:
            self.assertEqual(AmberConfig().dna_forcefield, "OL24")

    def test_normalize_dna_forcefield(self):
        cases = {
            "OL24": "OL24",
            "ol24": "OL24",
            "leaprc.DNA.OL24": "OL24",
            "leaprc.dna.ol24": "OL24",
            "OL21": "OL21",
            "leaprc.DNA.OL21": "OL21",
            "OL15": "OL15",
            "ol15": "OL15",
            "leaprc.DNA.OL15": "OL15",
            "gaff2": "gaff2",
            "leaprc.gaff2": "gaff2",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(pyedna_config.normalize_dna_forcefield(raw), expected)

    def test_charge_restraints_normalizes_forcefield(self):
        self.assertEqual(
            ChargeRestraints.from_config({"forcefield": "leaprc.DNA.OL24"}).forcefield,
            "OL24",
        )
        self.assertEqual(
            ChargeRestraints.from_config({"forcefield": "ol21"}).forcefield,
            "OL21",
        )
        self.assertEqual(
            ChargeRestraints.from_config({"forcefield": "OL15"}).forcefield,
            "OL15",
        )

    def test_dna_forcefield_lib_resolution(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lib_dir = root / "dat" / "leap" / "lib"
            lib_dir.mkdir(parents=True)
            for _, lib_name in pyedna_config.DNA_FORCEFIELD_FILES.values():
                (lib_dir / lib_name).write_text(SAMPLE_DA_LIB)

            fake_cfg = pyedna_config.PyeDNAConfig(
                amber=pyedna_config.AmberConfig(ambertools_home=root, pmemd_home=root),
                nab=pyedna_config.NabConfig(home=root),
                libraries=pyedna_config.LibraryConfig(
                    dye_dir=root, dna_dir=root, linker_dir=root
                ),
            )
            with patch.object(pyedna_config, "get_config", return_value=fake_cfg):
                self.assertEqual(
                    pyedna_config.dna_forcefield_lib("OL24").name,
                    "ff-nucleic-OL24.lib",
                )
                self.assertEqual(
                    pyedna_config.dna_forcefield_lib("leaprc.DNA.OL21").name,
                    "ff-nucleic-OL21.lib",
                )
                self.assertEqual(
                    pyedna_config.dna_forcefield_lib("ol15").name,
                    "DNA.OL15.lib",
                )
                with self.assertRaises(ValueError):
                    pyedna_config.dna_forcefield_lib("UNSUPPORTED")

    @unittest.skipUnless(HAS_RDKIT, "RDKit is not installed")
    def test_linker_load_charges_supports_ol24_ol21_ol15(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lib_dir = root / "dat" / "leap" / "lib"
            lib_dir.mkdir(parents=True)
            for _, lib_name in pyedna_config.DNA_FORCEFIELD_FILES.values():
                (lib_dir / lib_name).write_text(SAMPLE_DA_LIB)

            fake_cfg = pyedna_config.PyeDNAConfig(
                amber=pyedna_config.AmberConfig(ambertools_home=root, pmemd_home=root),
                nab=pyedna_config.NabConfig(home=root),
                libraries=pyedna_config.LibraryConfig(
                    dye_dir=root, dna_dir=root, linker_dir=root
                ),
            )
            with patch.object(pyedna_config, "get_config", return_value=fake_cfg):
                for ff in ("OL24", "OL21", "OL15"):
                    with self.subTest(forcefield=ff):
                        linker = LinkerDefinition(
                            name="diethyl_ether",
                            code="DE",
                            dye_cap="[CH3:1][C:2](=[O:3])",
                            core="[CH2:4][CH2:5][O:6][CH2:7][CH2:8]",
                            dna_cap="[O:9][P:10](=[O:11])([O-:12])[O:13][CH3:14]",
                            boundaries={
                                "three_prime": {"dye": [2, 4], "dna": [10, 13]},
                                "five_prime": {"dye": [2, 4], "dna": [9, 10]},
                            },
                            charge_restraints=ChargeRestraints.from_config(
                                {"forcefield": ff}
                            ),
                        )
                        charges = linker.load_charges()
                        self.assertAlmostEqual(charges[10], 1.1659)
                        self.assertAlmostEqual(charges[9], -0.4954)
                        self.assertAlmostEqual(charges[13], -0.5232)
                        self.assertAlmostEqual(charges[14], -0.0069)

    @unittest.skipUnless(HAS_DYELINK_DEPS, "MDAnalysis/RDKit/SciPy not installed")
    def test_dyelink_tleap_source_and_connect_frcmod(self):
        self.assertEqual(forcefield_id("leaprc.DNA.OL24"), "OL24")
        self.assertEqual(tleap_source("OL24", "dna"), "leaprc.DNA.OL24")
        self.assertEqual(tleap_source("ol21", "dna"), "leaprc.DNA.OL21")
        self.assertEqual(tleap_source("leaprc.DNA.OL15", "dna"), "leaprc.DNA.OL15")
        self.assertEqual(tleap_source("gaff2", "small"), "leaprc.gaff2")
        self.assertEqual(tleap_source("tip3p", "water"), "leaprc.water.tip3p")

        ol24_frcmod = resolve_connect_frcmod(EXAMPLE_LNK_DIR, "gaff2", "OL24")
        ol21_frcmod = resolve_connect_frcmod(EXAMPLE_LNK_DIR, "gaff2", "OL21")
        ol15_frcmod = resolve_connect_frcmod(EXAMPLE_LNK_DIR, "gaff2", "OL15")
        self.assertEqual(ol24_frcmod.name, "connectparams.frcmod")
        self.assertEqual(ol21_frcmod.name, "connectparams.frcmod")
        self.assertEqual(ol15_frcmod.name, "connectparms.frcmod")
        self.assertTrue(DyeLinkerConfig.from_names.__defaults__[1] == "OL24")


if __name__ == "__main__":
    unittest.main()
