
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px

CHEMIN_MODELE = Path("models/modele_detection.joblib")
CHEMIN_LOGO = Path("images/logo.png")
st.set_page_config(
    page_title="Détection des menaces IA",
    page_icon=str(CHEMIN_LOGO),
    layout="wide"
)
col_log, col_titre= st.columns([1,8])
with col_log:
    st.image(str(CHEMIN_LOGO),width=100)

with col_titre:
    st.title(" Détection des menaces en cybersécurité")
st.write(
    "Analyse du trafic réseau et détection des activités "
    "Potentiellement malveillantes par l'intelligence artificielle."
)
if not CHEMIN_MODELE.exists():
    st.error(
        "Modèle introuvable. Vérifiez que le fichier "
        "models/modele_detection.joblib existe."
    )
    st.stop()

@st.cache_resource
def charger_modele(chemin):
    return joblib.load(chemin)

modele = charger_modele(str(CHEMIN_MODELE))

colonnes_attendues =list(modele.feature_names_in_)


st.subheader("Importer les données réseau")

fichier = st.file_uploader(
    "Sélectionnez un fichier csv",
    type=["csv"]
)

if fichier is not None:
    try:
        donnees = pd.read_csv(fichier)

        st.write("Dimention du fichier :", donnees.shape)
        st.write("Aperçu des données :")
        st.dataframe(donnees.head())

        #retraiter des colonnes de résultat si elles sont présentes
        donnees_entree = donnees.drop(
            columns=["label", "attack_cat", "id"],
            errors="ignore"
        )

        #verification des variables.
        colonnes_manquantes = [
            c for c in colonnes_attendues
            if c not in donnees_entree.columns
        ]

        if colonnes_manquantes:
            st.error(
                "le fichier ne contient pas toutes les colonnes"
                "nécessaires au modèle."
            )
            st.write("Colonnes manquantes :", colonnes_manquantes)
            st.info(
                "Utilisez un csv compatible avec les caracteristiques"
                "du jeu de données UNSW-NB15."
            )
            st.stop()

        x = donnees_entree[colonnes_attendues]

        st.subheader("Analyse le trafic réseau")

        if st.button("Lancer la détection", type="primary",):
            with st.spinner("Analyse du trafic en cours..."):
                predictions = modele.predict(x)

            resultats = donnees.copy()

            resultats["prediction"] = predictions
            resultats["statut"] = resultats["prediction"].map({
                0: "Normal",
                1: "Suspect"
                })

            total = len(resultats)
            nb_suspects = int((predictions==1).sum())
            nb_normaux = int((predictions == 0).sum())
            proportion = (
                nb_suspects / total * 100 if total else 0
            )

            st.subheader("Résultats de l'analyse")

            col1, col2, col3 = st.columns(3)

            col1.metric("observations analysées", total)
            col2.metric("Activités suspectes", nb_suspects)
            col3.metric("Activités normal", nb_normaux)


            st.write(
                f"**Proportion d'activités suspectes :"
                f"{proportion:.2f} %**"
            )

            graphique = pd.DataFrame({
                "Statut": ["Normales", "Suspectes"],
                "Nombre": [nb_normaux, nb_suspects]
            }).set_index("Statut")

            ##st.bar_chart(graphique)
            #graphique 1:diagramme circulaire
            st.subheader("Répartition du trafic réseau")

            fig_circulaire = px.pie(
                graphique.reset_index(),
                names= "Statut",
                values="Nombre",
                title="Proportion des activité normales et suspectes",
                hole=0.4,
                color="Statut",
                color_discrete_map={
                    "Normales": "#16A36A",
                    "Suspectes": "#DC5555"
                }
            )
            st.plotly_chart(fig_circulaire, use_container_width=True)

            #graphique 2: histogramme
            st.subheader("Comparaison des activités détectées")

            fig_barres = px.bar(
                graphique.reset_index(),
                x="Statut",
                y="Nombre",
                color="Statut",
                text="Nombre",
                title="Nombre d'activité par statut",
                color_discrete_map={
                    "Normales" : "#16A36A",
                    "Suspectes" :"#E72A2A"
                }
            )
            fig_barres.update_traces(
                textposition="outside"
            )
            fig_barres.update_layout(
                xaxis_title="Statut des activités",
                yaxis_title="Nombre d'observations",
                showlegend=False
            )

            st.plotly_chart(fig_barres, use_container_width=True)

            st.subheader("Detail des prédiction")
            st.dataframe(resultats, use_container_width=True)

            #Téléchargement du rapport csv
            rapport = resultats.to_csv(index=False).encode("utf-8-sig")


            st.download_button(
                label="Télécharger le rapport CSV",
                data=rapport,
                file_name="rapport_detection.csv",
                mime="text/csv"
            )

            st.warning(
                "une prédiction supecte est une alert du modèle,"
                "pas une preuve certaine d'attaque. les resultats "
                "doivent être vérifiés par une analyse complémentaire."
            )
    except Exception as erreur:
        st.error(f"Impossible d'analyser le fichier : {erreur}")

else:
    st.info(
        "Importez un fichier csv pour commencer l'analyse."
    )

    st.caption(
        "Projet Stage I - Détection des menaces par intelligence artificielle"
    )

