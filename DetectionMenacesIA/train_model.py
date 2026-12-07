import os 
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

#chargement des donées
fichier= "data/UNSW_NB15_training-set.csv"
df = pd.read_csv(fichier)

print("Données chargées :", df.shape)

#separation des variables de la cible
#on exclut id et attack_cat pour évité les fuite de données.
x = df.drop(columns=["label", "attack_cat", "id"])
y= df["label"]


#identification des colonnes numérique et categorielles
colonnes_num = x.select_dtypes(include=["number"]).columns.tolist()
colonnes_cat = x.select_dtypes(exclude=["number"]).columns.tolist()


print ("Variables numériques :", len(colonnes_num))
print ("Variable categorielles :", len(colonnes_cat))

#Préparation des données
preparation = ColumnTransformer(
    transformers=[
        (
            "numeriques",
            SimpleImputer(strategy="median"),
            colonnes_num
        ),
        (
            "categorielle",
            Pipeline(steps=[
                ("imputation",SimpleImputer(strategy="most_frequent")),
                ("encodage",OneHotEncoder(handle_unknown="ignore"))
            ]),
            colonnes_cat
        )
    ]
)


#creation du model
modele= Pipeline(steps=[
    ("preparation",preparation),
    ("classification",RandomForestClassifier(
        n_estimators =100,
        class_weight ="balanced",
        random_state=42,
        n_jobs=1
    ))
])

#separation des données : 80% entrainement et 20% test
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDébut de l'entrainement")


#entrainement du modele

modele.fit(x_train, y_train)

print("Entrainement terminé")

#Évaluer le modèle sur les données de test
predictions =modele.predict(x_test)

print("\nAccuracy :", round(accuracy_score(y_test, predictions), 4))
print("Score F1 :", round(f1_score(y_test, predictions), 4))

print("\nRpport de classification :")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Attaque"]
))

print("Matrice de confusion :")
print(confusion_matrix(y_test, predictions))

#Sauvegarde du modele entrainé

os.makedirs("models", exist_ok=True)
joblib.dump(modele, "models/modele_detection.joblib")

print("\nModèle sauvegardé dans models/modele_detection.joblib")