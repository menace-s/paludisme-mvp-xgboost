# 🚀 Commandes pour Lancer le Projet

## **Terminal 1 : Lancer le Backend Flask**

```bash
# 1. Aller dans le dossier du projet
cd "C:\projets\projet interne\paludisme-mvp-xgboost"

# 2. Activer l'environnement virtuel
venv\Scripts\activate

# 3. Aller dans le backend
cd backend

# 4. Lancer Flask
python app.py
```

**✅ Vous devez voir :**
```
✅ Modèle chargé !
🚀 Serveur démarré sur http://localhost:5000
* Running on http://127.0.0.1:5000
```

**⚠️ Ne fermez pas ce terminal !**
Laissez-le tourner en arrière-plan.

---

## **Terminal 2 : Ouvrir le Frontend**

Ouvrez simplement le fichier dans votre navigateur :

```bash
# Option 1 : Depuis le terminal
cd "C:\projets\projet interne\paludisme-mvp-xgboost"
start frontend\index.html

# Option 2 : Double-cliquez sur le fichier
# frontend/index.html
```

---

## **⚠️ Si vous avez éteint le PC (relance complète)**

```bash
# 1. Ouvrir le terminal dans VSCode

# 2. Aller dans le projet
cd "C:\projets\projet interne\paludisme-mvp-xgboost"

# 3. Activer l'environnement virtuel
venv\Scripts\activate

# 4. Aller dans backend et lancer Flask
cd backend
python app.py

# 5. Dans votre explorateur Windows
# Double-cliquez sur frontend/index.html
```

---

## **🔁 Si vous modifiez le modèle (ré-entraînement)**

```bash
# 1. Activer l'environnement virtuel
venv\Scripts\activate

# 2. Regénérer les données (optionnel)
cd model
python generate_data.py

# 3. Ré-entraîner le modèle
python train_model.py

# 4. Copier le nouveau modèle dans backend
copy modele_paludisme.pkl ..\backend\

# 5. Relancer Flask
cd ..\backend
python app.py
```

---

## **📋 Résumé en 3 commandes essentielles**

```bash
# À chaque fois que vous voulez tester le projet :

cd "C:\projets\projet interne\paludisme-mvp-xgboost"
venv\Scripts\activate
cd backend && python app.py

# Puis ouvrez frontend/index.html dans le navigateur
```

---

**Lancez et dites-moi ce que vous voyez dans le navigateur ! 👇**