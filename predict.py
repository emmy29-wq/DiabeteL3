#!/usr/bin/env python3
"""
predict.py — Moteur d'inférence du prototype « Diabète silencieux : démasquer la maladie en 10 questions ».

Aucun entraînement : le script charge le pipeline LightGBM verrouillé en phase 6 (modele_final.joblib) et sa
configuration (configuration_finale.json : liste ordonnée des neuf variables et seuil exact), code et contrôle
les réponses, calcule le score et le compare au seuil.

Cible du modèle : diabète DÉCLARÉ dans le BRFSS 2015 (prédiabète et diabète gestationnel seul codés 0).
Le score n'est ni un diagnostic ni un risque futur. Prototype non validé cliniquement en Haïti.

SÉCURITÉ : joblib peut exécuter du code au chargement. Ne charger que l'artefact produit par la phase 6 ;
l'empreinte SHA-256 des trois artefacts est comparée à manifest_sha256.json, obligatoire (à conserver aussi hors du dépôt).

Utilisation
-----------
  python predict.py exemple_reponses.json          # neuf variables codées (JSON)
  python predict.py --csv profils.csv --sortie res.csv
  python predict.py --age 52 --sexe homme --poids 92 --taille 175 --sante 4 --alcool-verres 3 \
                    --hypertension oui --cholesterol non --controle oui --revenu 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd

VARIABLES = {'Age', 'Sex', 'BMI', 'GenHlth', 'HvyAlcoholConsump', 'HighBP', 'HighChol', 'CholCheck', 'Income'}
BINAIRES = {'Sex', 'HvyAlcoholConsump', 'HighBP', 'HighChol', 'CholCheck'}
LIMITES = {**{v: (0, 1) for v in BINAIRES}, 'Age': (1, 13), 'GenHlth': (1, 5), 'Income': (1, 8), 'BMI': (12, 98)}

# Libellé de chaque variable dans le questionnaire (messages d'erreur compréhensibles)
QUESTION = {'Age': 'Question 1 (âge)', 'Sex': 'Question 2 (sexe)', 'BMI': 'Questions 3–4 (poids et taille)',
            'GenHlth': 'Question 5 (santé générale)', 'HvyAlcoholConsump': 'Question 6 (alcool)',
            'HighBP': 'Question 7 (tension artérielle)', 'HighChol': 'Question 8 (cholestérol)',
            'CholCheck': 'Question 9 (contrôle du cholestérol)', 'Income': 'Question 10 (revenu)'}

INCOME = {1: 'Moins de 10 000 USD', 2: '10 000 à moins de 15 000 USD', 3: '15 000 à moins de 20 000 USD',
          4: '20 000 à moins de 25 000 USD', 5: '25 000 à moins de 35 000 USD', 6: '35 000 à moins de 50 000 USD',
          7: '50 000 à moins de 75 000 USD', 8: '75 000 USD et plus'}
SANTE = {1: 'Excellente', 2: 'Très bonne', 3: 'Bonne', 4: 'Passable', 5: 'Mauvaise'}

PREVALENCE_REFERENCE = 0.1393     # diabète déclaré dans les données d'entraînement (BRFSS 2015)
SEUIL_DOCUMENTE = 0.081           # valeur arrondie publiée au chapitre 4 (contrôle de cohérence seulement)
ARTEFACTS = ('modele_final.joblib', 'configuration_finale.json', 'resultats_finaux.json')


class ErreurReponse(ValueError):
    """Réponse manquante, inconnue ou hors du domaine autorisé : aucune prédiction n'est produite."""


class ErreurArtefact(RuntimeError):
    """Modèle ou configuration absent, altéré ou incompatible avec le questionnaire documenté."""


# ------------------------------------------------------------------------------------------------
# Contrôles et codage
# ------------------------------------------------------------------------------------------------
def nombre(v, nom, mini, maxi, entier=False):
    """Nombre fini dans [mini, maxi] ; les booléens et les textes sont refusés."""
    if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
        raise ErreurReponse(f'{nom} : réponse manquante ou non numérique.')
    if not mini <= v <= maxi or (entier and v != int(v)):
        raise ErreurReponse(f'{nom} : valeur hors du domaine autorisé ({mini} à {maxi}).')
    return int(v) if entier else float(v)


def coder_age(age):
    """Âge en années révolues -> classe BRFSS _AGEG5YR (1 = 18–24 … 12 = 75–79, 13 = 80 ans et plus)."""
    age = nombre(age, QUESTION['Age'], 18, 120, True)
    return 1 if age < 25 else min(13, 2 + (age - 25) // 5)


def livres_en_kg(livres):
    return nombre(livres, 'Poids (livres)', 44, 880) * 0.45359237


def pieds_pouces_en_cm(pieds, pouces=0):
    return (nombre(pieds, 'Taille (pieds)', 3, 8, True) * 12 + nombre(pouces, 'Taille (pouces)', 0, 11.99)) * 2.54


def calculer_imc(poids_kg, taille_cm):
    """IMC entier (convention du prototype : arrondi à l'entier le plus proche, demi vers le haut)."""
    poids_kg = nombre(poids_kg, 'Question 3 (poids, kg)', 20, 400)
    taille_cm = nombre(taille_cm, 'Question 4 (taille, cm)', 100, 250)
    imc = poids_kg / (taille_cm / 100) ** 2
    return nombre(math.floor(imc + 0.5), f'{QUESTION["BMI"]} : IMC calculé', 12, 98, True)


def coder_alcool(verres_par_semaine, sexe):
    """Définition BRFSS 2015 (_RFDRHV5) : plus de 14 verres par semaine (homme) ou plus de 7 (femme).
    Seuil historique de l'enquête, non une limite de consommation sûre."""
    v = nombre(verres_par_semaine, QUESTION['HvyAlcoholConsump'], 0, 300)
    sexe = nombre(sexe, QUESTION['Sex'], 0, 1, True)
    return int(v > (14 if sexe == 1 else 7))


def valider_codes(reponses):
    """Contrôle d'un profil codé BRFSS : exactement les neuf variables, chacune dans son domaine."""
    if not isinstance(reponses, dict) or set(reponses) != VARIABLES:
        manquantes = sorted(VARIABLES - set(reponses or {}))
        en_trop = sorted(set(reponses or {}) - VARIABLES)
        raise ErreurReponse('Les neuf variables attendues doivent être présentes, sans variable supplémentaire'
                            + (f' (manquantes : {", ".join(manquantes)})' if manquantes else '')
                            + (f' (en trop : {", ".join(en_trop)})' if en_trop else '') + '.')
    return {v: nombre(reponses[v], QUESTION[v], *LIMITES[v], entier=True) for v in sorted(VARIABLES)}


def coder_reponses(age, sexe, poids, taille_cm, sante, alcool, hypertension, cholesterol, controle_cholesterol,
                   revenu):
    """Dix réponses -> neuf variables codées. `alcool` est le code 0/1 (voir coder_alcool) ;
    poids en kg, taille en cm (voir livres_en_kg, pieds_pouces_en_cm pour les autres unités)."""
    return valider_codes({'Age': coder_age(age), 'Sex': sexe, 'BMI': calculer_imc(poids, taille_cm),
                          'GenHlth': sante, 'HvyAlcoholConsump': alcool, 'HighBP': hypertension,
                          'HighChol': cholesterol, 'CholCheck': controle_cholesterol, 'Income': revenu})


ARTEFACTS_PROTEGES = {'modele_final.joblib', 'configuration_finale.json', 'resultats_finaux.json'}


def decision(score, seuil):
    """1 = orientation vers un test de glycémie (score >= seuil, seuil exact non arrondi)."""
    return int(nombre(score, 'Score', 0, 1) >= nombre(seuil, 'Seuil', 0, 1))


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, 'rb') as f:
        for bloc in iter(lambda: f.read(65536), b''):
            h.update(bloc)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------
# Moteur
# ------------------------------------------------------------------------------------------------
class Predicteur:
    def __init__(self, dossier=None, verifier_empreintes=True):
        dossier = Path(dossier or Path(__file__).resolve().parent)

        # Contrôle d'intégrité obligatoire : le manifeste doit exister et couvrir les trois artefacts,
        # avant tout chargement (joblib peut exécuter du code au chargement).
        if verifier_empreintes:
            manifeste = dossier / 'manifest_sha256.json'
            if not manifeste.exists():
                raise ErreurArtefact('Manifeste d\'empreintes absent : manifest_sha256.json est obligatoire.')
            try:
                attendu = json.loads(manifeste.read_text(encoding='utf-8'))
            except (OSError, ValueError) as e:
                raise ErreurArtefact(f'Manifeste illisible : {e}') from e
            manquants = sorted(ARTEFACTS_PROTEGES - set(attendu))
            if manquants:
                raise ErreurArtefact(f'Manifeste incomplet, fichiers non répertoriés : {manquants}')
            for nom in sorted(ARTEFACTS_PROTEGES):
                if not (dossier / nom).exists() or sha256(dossier / nom) != attendu[nom]:
                    raise ErreurArtefact(f'Empreinte SHA-256 différente du manifeste : {nom}')

        try:
            config = json.loads((dossier / 'configuration_finale.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            raise ErreurArtefact(f'Configuration illisible : {e}') from e

        self.variables = list(config['variables'])
        if len(self.variables) != 9 or set(self.variables) != VARIABLES:
            raise ErreurArtefact('Configuration incompatible avec le questionnaire du chapitre 4.')
        self.seuil = float(config['seuil'])
        if not 0 < self.seuil < 1 or abs(self.seuil - SEUIL_DOCUMENTE) > 0.0005:
            raise ErreurArtefact('Seuil incompatible avec le seuil documenté (arrondi à 0,081).')
        self.config = config

        self.modele = joblib.load(dossier / 'modele_final.joblib')   # artefact de confiance uniquement
        from lightgbm import LGBMClassifier
        if list(self.modele.feature_names_in_) != self.variables:
            raise ErreurArtefact('Ordre des variables incohérent entre pipeline et configuration.')
        if [int(c) for c in self.modele.classes_] != [0, 1]:
            raise ErreurArtefact('Classes du modèle incompatibles.')
        if not isinstance(self.modele.named_steps['modele'], LGBMClassifier):
            raise ErreurArtefact('Le modèle attendu est LightGBM.')
        if self.modele.named_steps['modele'].get_params().get('class_weight') is not None:
            raise ErreurArtefact('Le modèle attendu est sans pondération des classes.')
        if self.modele.named_steps.get('reequilibrage') not in (None, 'passthrough'):
            raise ErreurArtefact('Le modèle attendu est sans rééchantillonnage.')

    def predire(self, reponses):
        codes = valider_codes(reponses)
        x = pd.DataFrame([codes], columns=self.variables)
        with warnings.catch_warnings():
            # Avertissement sans conséquence : les noms et l'ordre des colonnes sont contrôlés au chargement
            # (feature_names_in_ du pipeline) ; LightGBM reçoit ensuite le tableau transformé sans noms.
            warnings.filterwarnings('ignore', message='X does not have valid feature names')
            score = float(self.modele.predict_proba(x)[0, 1])
        classe = decision(score, self.seuil)
        return {'score': score, 'classe': classe, 'seuil': self.seuil,
                'rapport_prevalence': score / PREVALENCE_REFERENCE,
                'orientation': 'Test de glycémie recommandé' if classe else "Seuil d'orientation non atteint",
                'codes': codes}

    def predire_tableau(self, df):
        """Prédiction en lot ; les lignes invalides sont signalées dans la colonne 'erreur'."""
        lignes = []
        for _, ligne in df.iterrows():
            try:
                r = self.predire({v: ligne[v] for v in self.variables if v in ligne})
                lignes.append({'score': r['score'], 'classe': r['classe'], 'erreur': ''})
            except ErreurReponse as e:
                lignes.append({'score': None, 'classe': None, 'erreur': str(e)})
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(lignes)], axis=1)


def _oui_non(v):
    s = str(v).strip().lower()
    if s in {'1', 'oui', 'o', 'yes', 'true'}:
        return 1
    if s in {'0', 'non', 'n', 'no', 'false'}:
        return 0
    raise ErreurReponse(f'Réponse « {v} » : oui ou non attendu.')


def main(argv=None):
    p = argparse.ArgumentParser(description='Score de diabète déclaré à partir des dix réponses (aucun entraînement).')
    p.add_argument('reponses_json', nargs='?', type=Path, help='JSON des neuf variables codées')
    p.add_argument('--csv', type=Path, help='CSV de profils codés (une ligne par personne)')
    p.add_argument('--sortie', type=Path, help='CSV de sortie (avec --csv)')
    p.add_argument('--dossier', type=Path, default=Path(__file__).resolve().parent)
    for nom in ['age', 'poids', 'taille', 'alcool-verres']:
        p.add_argument(f'--{nom}', type=float)
    for nom in ['sexe', 'hypertension', 'cholesterol', 'controle']:
        p.add_argument(f'--{nom}')
    p.add_argument('--sante', type=int, help='1 excellente … 5 mauvaise')
    p.add_argument('--revenu', type=int, help='; '.join(f'{k} = {v}' for k, v in INCOME.items()))
    a = p.parse_args(argv)
    moteur = Predicteur(a.dossier)
    try:
        if a.csv:
            res = moteur.predire_tableau(pd.read_csv(a.csv))
            if a.sortie:
                res.to_csv(a.sortie, index=False)
                print(f'{len(res)} lignes écrites dans {a.sortie} ({(res["erreur"] != "").sum()} rejetées).')
            else:
                print(res.to_string(index=False))
            return 0
        if a.reponses_json:
            reponses = json.loads(a.reponses_json.read_text(encoding='utf-8'))
        else:
            sexe = {'femme': 0, 'f': 0, '0': 0, 'homme': 1, 'h': 1, 'm': 1, '1': 1}.get(str(a.sexe).lower())
            if sexe is None:
                raise ErreurReponse('Sexe : femme ou homme attendu.')
            reponses = coder_reponses(a.age, sexe, a.poids, a.taille, a.sante, coder_alcool(a.alcool_verres, sexe),
                                      _oui_non(a.hypertension), _oui_non(a.cholesterol), _oui_non(a.controle), a.revenu)
        print(json.dumps(moteur.predire(reponses), ensure_ascii=False, indent=2))
    except ErreurReponse as e:
        print(f'Calcul impossible : {e}')
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
