# Orienter vers le dépistage du diabète en 10 questions — prototype de recherche

Ce dossier contient l'application Streamlit et le moteur d'inférence du projet de fin d'études « Orienter vers le dépistage du diabète en 10 questions », réalisé par Emmlyne Emmanuel dans le cadre de la Licence 3 en Intelligence Artificielle & Data Mining (ESIH / Université Mohammed Premier). Il correspond aux livrables 2 et 5 et au chapitre 5 du mémoire.

**Application en ligne :** https://diabetel3-yxairbktpyffmr6rzaqutp.streamlit.app/

> L'outil est un prototype pour adultes. Il ne pose pas de diagnostic et n'estime pas un risque futur, et il n'a pas été validé cliniquement en Haïti. Sa cible est le diabète **déclaré** dans l'enquête BRFSS 2015 : le prédiabète et le diabète gestationnel seul y sont codés 0.

## Contenu

| Fichier | Rôle |
|---|---|
| `app.py` | Interface en trois onglets : questionnaire, résultats du projet (tableau de bord), à propos et limites |
| `predict.py` | Codage des réponses, contrôles, intégrité des artefacts, inférence et comparaison au seuil exact. Utilisable aussi en ligne de commande. |
| `modele_final.joblib` | Pipeline LightGBM verrouillé en phase 6, sans rééquilibrage |
| `configuration_finale.json` | Liste ordonnée des 9 variables et seuil exact (0,0809822…) |
| `resultats_finaux.json`, `metriques_test.csv`, `equite.csv`, `figures/` | Résultats de l'évaluation finale, affichés dans le tableau de bord |
| `manifest_sha256.json` | Empreintes SHA-256 des trois artefacts, **obligatoire** : sans lui, ou s'il ne répertorie pas les trois fichiers, le modèle n'est pas chargé. Conservez-en aussi une copie hors du dépôt. |
| `tests/test_predict.py` | 15 tests : 9 unitaires et 6 d'intégration sur le vrai pipeline (dont manifeste absent ou incomplet) |
| `tests/test_app.py` | 1 test de l'interface Streamlit (AppTest) : chargement, titre, questionnaire complet et résultat |
| `verifier_coherence.py`, `profils_reference.csv` | Comparaison du moteur au pipeline sur 303 profils : 3 fictifs et 300 tirés du développement |
| `.streamlit/config.toml` | Thème, pas de statistiques d'usage, pas de détail d'erreur affiché |
| `requirements.txt` | Versions de l'environnement qui a produit le modèle, plus Streamlit 1.67.0. Le notebook `Assemblage_Livrable_5_Colab.ipynb` le réécrit avec les versions de Colab. |

## Installation et vérification

Pour installer les dépendances et lancer les vérifications :

```sh
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verifier_coherence.py
python -m streamlit run app.py
```

L'application s'ouvre ensuite à l'adresse http://localhost:8501.

On peut aussi calculer un score en ligne de commande, sans passer par l'interface :

```sh
python predict.py --age 52 --sexe homme --poids 92 --taille 175 --sante 4 --alcool-verres 3 \
                  --hypertension oui --cholesterol non --controle oui --revenu 5
python predict.py --csv profils.csv --sortie resultats.csv
```

## Règles de fonctionnement

- **Seuil.** Le seuil exact du fichier JSON est toujours utilisé ; il n'est jamais remplacé par 0,081.
- **Contrôles au chargement.** Au démarrage, le moteur vérifie :
  - les empreintes SHA-256 ;
  - les 9 variables et leur ordre ;
  - les classes 0 et 1 ;
  - le type LightGBM ;
  - l'absence de pondération et de rééchantillonnage.

  Si l'un de ces contrôles échoue, l'application n'affiche aucune orientation.
- **Réponses manquantes ou inconnues.** Une réponse manquante bloque le calcul. Une réponse « je ne sais pas » aux questions 7 à 9, ou « préfère ne pas répondre » au revenu, le bloque aussi : elle n'est jamais assimilée à « non ».
- **Unités.** Le poids et la taille peuvent être saisis en kg et cm, ou en livres et pieds/pouces.
- **IMC.** L'IMC est arrondi à l'entier le plus proche, demi vers le haut. C'est une convention du prototype, à confirmer par rapport à la préparation originale du jeu de données.
- **Alcool.** Le nombre de verres par semaine est converti selon la définition du BRFSS 2015 : plus de 14 verres pour un homme, plus de 7 pour une femme. Ce seuil n'est pas une limite de consommation sans risque.
- **Revenu.** Les catégories de revenu sont celles de l'enquête américaine, en dollars US, et ne sont pas adaptées au contexte haïtien.

## Déploiement de démonstration

Pour publier une démonstration sur Streamlit Community Cloud :

1. Déposez ce dossier dans un dépôt GitHub.
2. Sur Streamlit Community Cloud, sélectionnez `app.py` comme fichier principal et choisissez la même version de Python que celle indiquée en tête de `requirements.txt`.

Ne publiez ni le fichier CSV du BRFSS, ni les partitions, ni les prédictions individuelles.

## Sécurité et confidentialité

- **Artefacts.** Ne chargez que les fichiers joblib produits par le projet, car joblib peut exécuter du code au chargement.
- **Données saisies.**
  - L'application ne demande aucune donnée nominative et ne sauvegarde aucune réponse.
  - Les réponses transitent toutefois par le serveur qui l'héberge. Ne saisissez pas de données réelles sur un hébergement de démonstration non approuvé.
- **Usage réel.** Un usage opérationnel en Haïti demande au préalable une validation locale, une adaptation linguistique et culturelle, une recette auprès d'utilisateurs et une revue de confidentialité.
