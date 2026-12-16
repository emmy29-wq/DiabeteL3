"""Tests du moteur predict.py : unitaires (codage, bornes, seuil) et d'intégration (pipeline verrouillé réel).
Lancer depuis le dossier de l'application :  python -m unittest discover -s tests -v
"""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOSSIER))
from predict import (Predicteur, ErreurReponse, ErreurArtefact, coder_age, calculer_imc, coder_alcool,  # noqa: E402
                     coder_reponses, valider_codes, decision, livres_en_kg, pieds_pouces_en_cm)


class TestCodage(unittest.TestCase):
    def test_age(self):
        for age, code in [(18, 1), (24, 1), (25, 2), (29, 2), (30, 3), (54, 7), (79, 12), (80, 13), (120, 13)]:
            self.assertEqual(coder_age(age), code)

    def test_age_invalide(self):
        for v in [17, 121, None, 25.5, float('nan'), True, '45']:
            with self.assertRaises(ValueError):
                coder_age(v)

    def test_imc(self):
        self.assertEqual(calculer_imc(80, 175), 26)
        self.assertEqual(calculer_imc(70, 170), 24)
        self.assertEqual(calculer_imc(92, 175), 30)

    def test_imc_invalide(self):
        for p, t in [(70, 0), (None, 170), (20, 250), (400, 100), (float('inf'), 170)]:
            with self.assertRaises(ValueError):
                calculer_imc(p, t)

    def test_unites(self):
        self.assertAlmostEqual(livres_en_kg(200), 90.718474, places=5)
        self.assertAlmostEqual(pieds_pouces_en_cm(5, 9), 175.26, places=2)

    def test_alcool(self):
        self.assertEqual(coder_alcool(14, 1), 0)
        self.assertEqual(coder_alcool(15, 1), 1)
        self.assertEqual(coder_alcool(7, 0), 0)
        self.assertEqual(coder_alcool(8, 0), 1)
        with self.assertRaises(ValueError):
            coder_alcool(-1, 0)

    def test_codes(self):
        x = coder_reponses(45, 0, 70, 170, 3, 0, 0, 0, 1, 4)
        self.assertEqual(len(x), 9)
        for v, c in [('HighBP', 2), ('Income', 0), ('GenHlth', 6), ('Sex', 0.5), ('BMI', 99), ('Age', 14)]:
            with self.assertRaises(ValueError):
                valider_codes(dict(x, **{v: c}))
        with self.assertRaises(ValueError):
            valider_codes(dict(x, extra=1))
        del x['Age']
        with self.assertRaises(ValueError):
            valider_codes(x)

    def test_reponse_inconnue_bloquee(self):
        # « Je ne sais pas » (code 2) n'est jamais assimilé à « non »
        with self.assertRaises(ErreurReponse):
            coder_reponses(45, 0, 70, 170, 3, 0, 2, 0, 1, 4)

    def test_seuil(self):
        s = 0.081123  # seuil fictif pour test unitaire uniquement
        self.assertEqual(decision(math.nextafter(s, 0), s), 0)
        self.assertEqual(decision(s, s), 1)
        self.assertEqual(decision(math.nextafter(s, 1), s), 1)


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DOSSIER / 'modele_final.joblib').exists():
            raise unittest.SkipTest('modele_final.joblib absent')
        cls.moteur = Predicteur(DOSSIER)

    def test_artefact(self):
        cfg = json.loads((DOSSIER / 'configuration_finale.json').read_text(encoding='utf-8'))
        self.assertEqual(self.moteur.variables, cfg['variables'])
        self.assertEqual(self.moteur.seuil, cfg['seuil'])           # seuil exact, jamais remplacé par 0,081
        self.assertNotEqual(self.moteur.seuil, 0.081)

    def test_coherence_profils_reference(self):
        d = pd.read_csv(DOSSIER / 'profils_reference.csv', float_precision='round_trip')
        for _, row in d.iterrows():
            r = self.moteur.predire({v: int(row[v]) for v in self.moteur.variables})
            self.assertTrue(np.isclose(r['score'], row['score_reference'], rtol=0, atol=1e-10), row['profil'])
            self.assertEqual(r['classe'], int(row['classe_reference']), row['profil'])

    def test_monotonie_attendue(self):
        # Profil identique sauf l'hypertension connue : le score ne doit pas baisser (contrôle de bon sens)
        base = coder_reponses(55, 1, 90, 172, 3, 0, 0, 0, 1, 5)
        self.assertGreaterEqual(self.moteur.predire(dict(base, HighBP=1))['score'], self.moteur.predire(base)['score'])

    def test_empreinte_alteree(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for f in ['modele_final.joblib', 'configuration_finale.json', 'resultats_finaux.json', 'manifest_sha256.json']:
                shutil.copy(DOSSIER / f, tmp)
            with open(Path(tmp) / 'resultats_finaux.json', 'a', encoding='utf-8') as fh:
                fh.write(' ')
            with self.assertRaises(ErreurArtefact):
                Predicteur(tmp)

    def test_manifeste_absent(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for f in ['modele_final.joblib', 'configuration_finale.json', 'resultats_finaux.json']:
                shutil.copy(DOSSIER / f, tmp)
            with self.assertRaises(ErreurArtefact):          # manifeste obligatoire
                Predicteur(tmp)

    def test_manifeste_incomplet(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for f in ['modele_final.joblib', 'configuration_finale.json', 'resultats_finaux.json']:
                shutil.copy(DOSSIER / f, tmp)
            manifeste = json.loads((DOSSIER / 'manifest_sha256.json').read_text(encoding='utf-8'))
            manifeste.pop('modele_final.joblib')
            (Path(tmp) / 'manifest_sha256.json').write_text(json.dumps(manifeste), encoding='utf-8')
            with self.assertRaises(ErreurArtefact):          # les trois artefacts doivent être répertoriés
                Predicteur(tmp)


if __name__ == '__main__':
    unittest.main()
