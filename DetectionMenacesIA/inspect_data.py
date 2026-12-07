import pandas as pd


fichier="data/UNSW_NB15_training-set.csv"


df = pd.read_csv(fichier)


print("Dimention du jeu de données :", df.shape)
print("\nPremière observations :")
print(df.head())

print("\nColonnes disponibles :")
print(df.columns.tolist())

print("\nRépartition des classes :")
print(df["label"].value_counts())