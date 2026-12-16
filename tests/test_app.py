"""Test de l'interface Streamlit (AppTest) : l'application se charge sans erreur, affiche le bon titre et
calcule un score pour un questionnaire complet. Lancer depuis le dossier de l'application :
python -m unittest discover -s tests -v
"""
import unittest
from pathlib import Path

DOSSIER = Path(__file__).resolve().parents[1]

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # Streamlit absent de l'environnement de test
    AppTest = None


@unittest.skipIf(AppTest is None, 'streamlit non installé')
class TestInterface(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(str(DOSSIER / 'app.py'), default_timeout=60).run()

    def test_interface_questionnaire_complet(self):
        at = self.at
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(at.title[0].value, 'Orienter vers le dépistage du diabète en 10 questions')
        at.number_input(key='0_age').set_value(55)
        at.radio(key='0_sexe').set_value(0)
        at.number_input(key='0_poids').set_value(85.0)
        at.number_input(key='0_taille').set_value(165.0)
        at.radio(key='0_sante').set_value(3)
        at.number_input(key='0_alcool').set_value(2)
        at.radio(key='0_bp').set_value(1)
        at.radio(key='0_chol').set_value(1)
        at.radio(key='0_check').set_value(1)
        at.selectbox(key='0_revenu').set_value(4)
        at.checkbox(key='0_consentement').check()
        bouton = [b for b in at.button if b.label == 'Calculer le score'][0]
        bouton.click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        textes = ' '.join(m.value for m in at.markdown)
        self.assertIn('Comment lire ce score', textes)
        self.assertIn('neuf diabètes déclarés sur dix', textes)
        self.assertTrue(any('Test de glycémie recommandé' in e.value for e in at.error))


if __name__ == '__main__':
    unittest.main()
