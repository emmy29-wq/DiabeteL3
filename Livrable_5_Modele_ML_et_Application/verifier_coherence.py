"""Contrôle d'intégration : le moteur predict.py redonne exactement les scores et classes du pipeline verrouillé
sur des profils de référence (fictifs ou de développement). Aucun réentraînement, aucune nouvelle évaluation sur le test."""
import argparse
import numpy as np
import pandas as pd
from predict import Predicteur

p = argparse.ArgumentParser()
p.add_argument('profils_csv', nargs='?', default='profils_reference.csv',
               help='Profils codés avec colonnes score_reference et classe_reference')
p.add_argument('--dossier', default='.')
p.add_argument('--sortie', default='resultats_tests_coherence.csv')
a = p.parse_args()

moteur = Predicteur(a.dossier)
d = pd.read_csv(a.profils_csv, float_precision='round_trip')
assert len(d) > 0
lignes = []
for _, row in d.iterrows():
    r = moteur.predire({v: int(row[v]) for v in moteur.variables})
    lignes.append(dict(profil=row['profil'], score_reference=row['score_reference'], score_script=r['score'],
                       ecart=abs(r['score'] - row['score_reference']), classe_reference=int(row['classe_reference']),
                       classe_script=r['classe']))
res = pd.DataFrame(lignes)
res['conforme'] = np.isclose(res.score_script, res.score_reference, rtol=0, atol=1e-10) & \
                  (res.classe_script == res.classe_reference)
res.to_csv(a.sortie, index=False)
print(f'{len(res)} profils ; écart maximal {res.ecart.max():.2e} ; classes identiques : '
      f'{(res.classe_script == res.classe_reference).all()} ; conformes : {res.conforme.sum()}/{len(res)}')
assert res.conforme.all(), 'Incohérence entre le moteur et le pipeline verrouillé'
