import pandas as pd
import numpy as np
from datetime import datetime

# Fixer la graine aléatoire pour la reproductibilité
np.random.seed(42)

# Nombre de patients
n_patients = 300

print("🔄 Génération de 300 données patients simulées...")

# Génération des données
data = {
    'id_patient': range(1, n_patients + 1),
    'age': np.random.randint(1, 80, n_patients),
    'sexe': np.random.choice(['M', 'F'], n_patients),
    'temperature': np.round(np.random.uniform(36.0, 41.5, n_patients), 1),
    'fievre': np.random.choice(['Oui', 'Non'], n_patients, p=[0.6, 0.4]),
    'maux_tete': np.random.choice(['Oui', 'Non'], n_patients, p=[0.55, 0.45]),
    'frissons': np.random.choice(['Oui', 'Non'], n_patients, p=[0.5, 0.5]),
    'fatigue': np.random.choice(['Oui', 'Non'], n_patients, p=[0.65, 0.35]),
    'nausees': np.random.choice(['Oui', 'Non'], n_patients, p=[0.4, 0.6]),
    'douleurs_musculaires': np.random.choice(['Oui', 'Non'], n_patients, p=[0.45, 0.55]),
    'saison_pluies': np.random.choice(['Oui', 'Non'], n_patients, p=[0.5, 0.5]),
    'distance_lac_km': np.round(np.random.uniform(0.1, 50, n_patients), 1),
    'zone_risque': np.random.choice(['Elevee', 'Moyenne', 'Faible'], n_patients, p=[0.3, 0.4, 0.3])
}

df = pd.DataFrame(data)

# Logique pour déterminer le résultat du test (basée sur des règles médicales simplifiées)
def determiner_resultat(row):
    score = 0
    
    # Facteurs cliniques
    if row['temperature'] >= 38.5:
        score += 25
    if row['fievre'] == 'Oui':
        score += 15
    if row['frissons'] == 'Oui':
        score += 15
    if row['maux_tete'] == 'Oui':
        score += 10
    if row['fatigue'] == 'Oui':
        score += 10
    if row['nausees'] == 'Oui':
        score += 8
    if row['douleurs_musculaires'] == 'Oui':
        score += 7
    
    # Facteurs environnementaux
    if row['saison_pluies'] == 'Oui':
        score += 15
    if row['distance_lac_km'] < 5:
        score += 20
    elif row['distance_lac_km'] < 15:
        score += 10
    
    if row['zone_risque'] == 'Elevee':
        score += 15
    elif row['zone_risque'] == 'Moyenne':
        score += 8
    
    # Ajout d'un peu de variabilité aléatoire (±10%)
    score += np.random.randint(-10, 10)
    
    # Déterminer le résultat (seuil à 60)
    return 'Positif' if score >= 60 else 'Negatif'

df['resultat_test'] = df.apply(determiner_resultat, axis=1)

# Ajouter la date de consultation
dates = pd.date_range(start='2024-01-01', end='2024-12-31', periods=n_patients)
df['date_consultation'] = dates.strftime('%Y-%m-%d')

# Statistiques du dataset
print("\n📊 Statistiques du dataset généré :")
print(f"   - Total patients : {len(df)}")
print(f"   - Positifs : {(df['resultat_test'] == 'Positif').sum()} ({(df['resultat_test'] == 'Positif').sum()/len(df)*100:.1f}%)")
print(f"   - Négatifs : {(df['resultat_test'] == 'Negatif').sum()} ({(df['resultat_test'] == 'Negatif').sum()/len(df)*100:.1f}%)")
print(f"   - Âge moyen : {df['age'].mean():.1f} ans")
print(f"   - Température moyenne : {df['temperature'].mean():.1f}°C")

# Sauvegarder le CSV
output_file = 'donnees_paludisme.csv'
df.to_csv(output_file, index=False, encoding='utf-8')
print(f"\n✅ Fichier '{output_file}' créé avec succès !")
print(f"   Placez ce fichier dans le dossier 'data/' de votre projet")

# Afficher un aperçu
print("\n👀 Aperçu des 5 premières lignes :")
print(df.head())

print("\n🎯 Prochaine étape : Entraîner le modèle IA avec ces données !")