"""
app.py — Application Streamlit « Orienter vers le dépistage du diabète en 10 questions »

Lancer :  python -m streamlit run app.py
Aucune réponse n'est enregistrée par l'application (ni fichier, ni base, ni journal applicatif).
"""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from predict import (Predicteur, ErreurReponse, ErreurArtefact, coder_reponses, coder_alcool, livres_en_kg,
                     pieds_pouces_en_cm, INCOME, SANTE, PREVALENCE_REFERENCE)

DOSSIER = Path(__file__).resolve().parent
FIG = DOSSIER / 'figures'
NE_SAIT_PAS = 2

st.set_page_config(page_title='Dépistage du diabète – 10 questions', page_icon='🩺', layout='centered')


@st.cache_resource
def charger():
    return Predicteur(DOSSIER)


@st.cache_data
def tableaux():
    res = json.loads((DOSSIER / 'resultats_finaux.json').read_text(encoding='utf-8'))
    return res, pd.read_csv(DOSSIER / 'equite.csv'), pd.read_csv(DOSSIER / 'metriques_test.csv')


def fr(x, d=1):
    return f'{x:.{d}f}'.replace('.', ',')


st.title('Orienter vers le dépistage du diabète en 10 questions')
st.subheader('10 questions pour une orientation vers le dépistage')
st.warning('Prototype de recherche pour adultes, fondé sur l\'enquête américaine BRFSS 2015. Non validé cliniquement '
           'en Haïti. Il ne pose pas de diagnostic et ne remplace pas un professionnel de santé.')

try:
    moteur = charger()
except Exception:
    st.error('Le modèle ou sa configuration est indisponible ou incompatible. Aucune orientation ne peut être '
             'fournie. Contactez le responsable technique.')
    st.stop()

onglet_q, onglet_r, onglet_a = st.tabs(['📝 Questionnaire', '📊 Résultats du projet', 'ℹ️ À propos et limites'])

# =================================================================================================
with onglet_q:
    st.info('Si vous avez déjà un diabète diagnostiqué, poursuivez votre suivi médical. En cas de symptômes '
            '(soif intense, envies fréquentes d\'uriner, fatigue, amaigrissement), consultez quel que soit le score.')

    if 'generation' not in st.session_state:
        st.session_state.generation = 0
    if st.button('🔄 Nouveau questionnaire'):
        st.session_state.generation += 1
        st.rerun()
    g = st.session_state.generation

    def choix(label, options, noms, cle, **kw):
        return st.radio(label, options, format_func=lambda x: noms[x], index=None, key=f'{g}_{cle}',
                        horizontal=True, **kw)

    def binaire(label, cle):
        return choix(label, [0, 1, NE_SAIT_PAS], {0: 'Non', 1: 'Oui', NE_SAIT_PAS: 'Je ne sais pas'}, cle)

    unite = st.radio('Unités pour le poids et la taille', ['kg et cm', 'livres et pieds/pouces'], horizontal=True,
                     key=f'{g}_unite')

    with st.form(f'questionnaire_{g}'):
        st.markdown('#### Vous')
        age = st.number_input('1. Quel âge avez-vous (années révolues) ?', min_value=18, max_value=120, value=None,
                              step=1, key=f'{g}_age')
        sexe = choix('2. Quel est votre sexe ?', [0, 1], {0: 'Femme', 1: 'Homme'}, 'sexe')
        c1, c2 = st.columns(2)
        if unite == 'kg et cm':
            poids = c1.number_input('3. Poids (kg)', min_value=20.0, max_value=400.0, value=None, step=0.5,
                                    key=f'{g}_poids')
            taille = c2.number_input('4. Taille (cm)', min_value=100.0, max_value=250.0, value=None, step=1.0,
                                     key=f'{g}_taille')
        else:
            poids = c1.number_input('3. Poids (livres)', min_value=44.0, max_value=880.0, value=None, step=1.0,
                                    key=f'{g}_livres')
            cp, ci = c2.columns(2)
            pieds = cp.number_input('4. Taille : pieds', min_value=3, max_value=8, value=None, step=1, key=f'{g}_pieds')
            pouces = ci.number_input('pouces', min_value=0, max_value=11, value=None, step=1, key=f'{g}_pouces')
        sante = choix('5. Diriez-vous que votre santé en général est…', list(SANTE), SANTE, 'sante')
        verres = st.number_input("6. Combien de verres d'alcool buvez-vous en moyenne par semaine ?", min_value=0,
                                 max_value=300, value=None, step=1, key=f'{g}_alcool',
                                 help="Un verre = une bière, un verre de vin ou une dose d'alcool fort. Indiquez 0 si "
                                      "vous ne buvez pas.")
        st.caption('Le modèle utilise la définition du BRFSS 2015 (plus de 14 verres par semaine pour un homme, plus de 7 '
                   'pour une femme), qui n\'est pas une limite de consommation sans risque.')

        st.markdown('#### Votre suivi médical')
        bp = binaire('7. Un médecin ou un soignant vous a-t-il déjà dit que votre tension artérielle était élevée ?', 'bp')
        chol = binaire('8. Un médecin ou un soignant vous a-t-il déjà dit que votre cholestérol était élevé ?', 'chol')
        check = binaire('9. Avez-vous fait contrôler votre cholestérol (prise de sang) au cours des 5 dernières années ?',
                        'check')

        st.markdown('#### Votre situation')
        revenu = st.selectbox('10. Revenu annuel du ménage (catégories de l\'enquête américaine, en dollars US)',
                              list(INCOME) + [0], index=None, key=f'{g}_revenu',
                              format_func=lambda x: INCOME.get(x, 'Ne sait pas / préfère ne pas répondre'),
                              placeholder='Choisir une catégorie')
        st.caption('Catégories du modèle américain, non adaptées au contexte haïtien.')

        consentement = st.checkbox('J\'ai compris que cet outil est un prototype de recherche qui ne pose pas de '
                                   'diagnostic, et je souhaite continuer.', key=f'{g}_consentement')
        envoye = st.form_submit_button('Calculer le score', type='primary', width='stretch')

    def traiter():
        if not consentement:
            st.warning('Veuillez cocher la case de compréhension des limites avant le calcul.')
            return
        if unite == 'kg et cm':
            mesures = {'3': poids, '4': taille}
        else:
            mesures = {'3': poids, '4': pieds}
        valeurs = {'1': age, '2': sexe, **mesures, '5': sante, '6': verres, '7': bp, '8': chol, '9': check,
                   '10': revenu}
        manquantes = [q for q, v in valeurs.items() if v is None]
        inconnues = [q for q, v in {'7': bp, '8': chol, '9': check}.items() if v == NE_SAIT_PAS] + \
                    (['10'] if revenu == 0 else [])
        if manquantes or inconnues:
            msg = ['**Calcul impossible.**']
            if manquantes:
                msg.append(f'Question(s) sans réponse : {", ".join(manquantes)}.')
            if inconnues:
                msg.append(f'Réponse « je ne sais pas » à la (aux) question(s) {", ".join(inconnues)} : le prototype '
                           'n\'assimile pas une réponse inconnue à « non », car cela pourrait sous-estimer le score. '
                           'Une mesure de la tension ou du cholestérol en pharmacie ou au centre de santé permet de '
                           'répondre.')
            st.warning(' '.join(msg))
            return
        try:
            if unite == 'kg et cm':
                poids_kg, taille_cm = poids, taille
            else:
                poids_kg, taille_cm = livres_en_kg(poids), pieds_pouces_en_cm(pieds, pouces or 0)
            codes = coder_reponses(age, sexe, poids_kg, taille_cm, sante, coder_alcool(verres, sexe), bp, chol, check,
                                   revenu)
            r = moteur.predire(codes)
        except ErreurReponse as e:
            st.warning(f'Calcul impossible : {e}')
            return
        except Exception:
            st.error('Le calcul a échoué. Aucune orientation automatique ne peut être fournie.')
            return

        st.divider()
        st.subheader('Votre résultat')
        c1, c2 = st.columns(2)
        c1.metric('Score estimé de diabète déclaré', f'{fr(100 * r["score"])} %')
        c2.metric("Seuil d'orientation", f'{fr(100 * r["seuil"])} %')
        st.progress(min(r['score'], 1.0))
        if r['classe']:
            st.error('**Test de glycémie recommandé.** Consultez un centre de santé, une pharmacie ou un professionnel '
                     'pour un test approprié. Beaucoup de personnes orientées n\'ont pas de diabète : le test sert à le '
                     'vérifier.')
        else:
            st.success("**Seuil d'orientation non atteint.** Ce résultat n'exclut pas un diabète ; un dépistage peut "
                       'rester indiqué selon votre situation.')
        n = max(1, round(100 * r['score']))
        st.markdown(f'**Comment lire ce score ?** Ce score est une estimation produite par le modèle à partir de vos '
                    'réponses ; ce n\'est pas une probabilité clinique validée pour votre situation. À titre indicatif, '
                    f'dans l\'enquête BRFSS 2015 (adultes américains), environ **{n} personnes sur 100** ayant un score '
                    f'proche de {fr(100 * r["score"], 0)} % avaient un diabète déclaré (moyenne de l\'enquête : '
                    f'{fr(100 * PREVALENCE_REFERENCE)} %). Lors de l\'évaluation sur les données BRFSS, ce seuil a '
                    'permis de repérer environ neuf diabètes déclarés sur dix.')
        if age < 40:
            st.warning('Chez les 18–39 ans, le modèle n\'a repéré qu\'environ la moitié des diabètes déclarés lors de '
                       'l\'évaluation. Un score bas est particulièrement peu rassurant dans ce groupe.')
        if check == 0:
            st.info('Votre cholestérol n\'a pas été contrôlé récemment. Si votre tension et votre cholestérol n\'ont '
                    'jamais été mesurés, le score peut être sous-estimé : un contrôle est utile.')
        st.caption(f'IMC calculé : {codes["BMI"]} kg/m². Le score ne mesure pas le risque futur de développer un '
                   'diabète ; il ne confirme ni n\'exclut la maladie.')

    if envoye:
        traiter()

# =================================================================================================
with onglet_r:
    res, eq, met = tableaux()
    st.subheader('Évaluation finale sur le jeu de test indépendant')
    st.caption(f'{res["Nombre_observations"]:,} personnes jamais utilisées pour construire le modèle, évaluées une '
               f'seule fois au seuil {fr(res["Seuil"], 3)}.'.replace(',', ' ', 1))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Rappel', fr(res['Rappel'], 3), help='Part des diabètes déclarés repérés')
    c2.metric('Précision', fr(res['Precision'], 3), help='Part de diabètes déclarés parmi les personnes orientées')
    c3.metric('AUC ROC', fr(res['AUC_ROC'], 3))
    c4.metric('AP (AUC PR)', fr(res['AP'], 3), help='Référence sans modèle : 0,139')
    met = met.assign(**{'IC 95 %': met.apply(lambda l: f'{fr(l.IC95_inf, 3)} – {fr(l.IC95_sup, 3)}', axis=1),
                        'Estimation': met.Estimation.map(lambda x: fr(x, 3))})
    st.dataframe(met[['Mesure', 'Estimation', 'IC 95 %']], hide_index=True, width='stretch')

    def figure(nom, legende):
        if (FIG / nom).exists():
            st.image(str(FIG / nom), caption=legende, width='stretch')

    st.subheader('Combien de questions faut-il ?')
    figure('fig_p5_courbes_questions.png', 'AP selon le nombre de réponses : 10 réponses conservent 98,6 % de l\'AP du '
           'modèle à 21 variables (LightGBM). Sans les questions qui supposent un suivi médical (tirets), la perte '
           'atteint environ 4 points.')
    st.subheader('Rééquilibrage des classes')
    figure('fig_p4_cartes_thermiques.png', 'Le rééquilibrage change peu la discrimination ; il déplace surtout le seuil.')
    st.subheader('Matrice de confusion et calibration')
    figure('fig_p6_confusion.png', 'Matrice de confusion sur le test au seuil retenu.')
    figure('fig_p6_courbes_calibration.png', 'Courbes ROC et précision-rappel ; calibration par déciles.')
    st.subheader('Équité entre sous-groupes')
    figure('fig_p6_equite.png', 'Rappel, précision et spécificité par sous-groupe (IC 95 % de Wilson).')
    eq = eq.assign(Variable=eq.Variable.map({'Sexe': 'Sexe', 'Groupe_age': 'Âge', 'Groupe_revenu': 'Revenu',
                                             'Groupe_education': 'Éducation'}))
    st.dataframe(eq[['Variable', 'Modalite', 'Effectif', 'Effectif_positif', 'Rappel', 'Precision', 'Specificite']]
                 .rename(columns={'Modalite': 'Modalité', 'Effectif_positif': 'Diabètes déclarés',
                                  'Precision': 'Précision', 'Specificite': 'Spécificité'}).round(3),
                 hide_index=True, width='stretch')
    st.subheader('Ce qui pèse dans le score')
    figure('fig_p5_shap_essaim_LightGBM.png', 'Valeurs SHAP (modèle à 21 variables) : un IMC élevé, une santé perçue '
           'mauvaise, un âge avancé et une hypertension connue augmentent le score. Ces effets décrivent le modèle, '
           'pas des causes.')

# =================================================================================================
with onglet_a:
    st.subheader('Le modèle')
    st.markdown(f"""
- **Données** : CDC Diabetes Health Indicators (BRFSS 2015), 253 680 réponses. Cible : diabète **déclaré** ;
  le prédiabète et le diabète gestationnel seul sont comptés comme « non ».
- **Modèle** : LightGBM sans rééquilibrage, 9 variables (10 réponses, l'IMC demandant le poids et la taille).
- **Seuil** : {fr(moteur.seuil, 4)}, choisi sur les prédictions hors pli pour repérer au moins 90 % des diabètes
  déclarés ; il n'a pas été réajusté après l'évaluation sur le test.
- **Test indépendant** (50 736 personnes) : rappel 0,895 ; précision 0,254 ; spécificité 0,574 ; AP 0,418 ;
  AUC ROC 0,825. Ce ne sont pas des performances cliniques validées en Haïti.
""")
    st.subheader('Limites')
    st.markdown("""
- Le score n'est **pas un diagnostic** et ne prédit pas un risque futur.
- Trois questions supposent un **suivi médical antérieur** (tension, cholestérol, contrôle du cholestérol) ;
  l'absence d'antécédents médicaux connus peut influencer le score et limiter la capacité de détection du modèle.
- Rappel d'environ 50 % chez les **18–39 ans** et plus faible pour les revenus ou niveaux d'études élevés.
- Catégories de **revenu** américaines ; une version haïtienne exige adaptation, validation locale et recalibration.
- Avec une prévalence plus faible que dans l'enquête, une plus grande part des personnes orientées n'aura pas de diabète.
""")
    st.subheader('Confidentialité')
    st.markdown("L'application ne demande ni nom ni coordonnées et n'enregistre aucune réponse. Les réponses transitent "
                "toutefois par le serveur qui héberge l'application : ne saisissez pas de données réelles sur un "
                "hébergement de démonstration non approuvé.")
