# DARWIN — Algorithmes génétiques et neuroévolution

DARWIN est un projet de simulation où un réseau neuronal contrôle un humanoïde. Un algorithme génétique fait évoluer les paramètres du réseau à partir des résultats de chaque essai. Le projet utilise Python, Gymnasium et MuJoCo.

## Le laboratoire

| Chapitre | Fichier à utiliser | Départ de l’entraînement |
|---|---|---|
| 1 · Évolution génétique | Compléter `exercice_01/evolution.py`. | Population aléatoire |
| 2 · Réseau neuronal | Compléter `exercice_02/neural_network.py`. | Génome fourni dans `exercice_02/genomes/depart.npy` |
| 3 · Entraînement (bonus) | Copier les deux fonctions expliquées dans le chapitre dans `exercice_03/training.py`. | Génome fourni dans `exercice_03/genomes/depart.npy` |

Chaque exercice est indépendant. Les deux génomes de départ sont fournis. Les chapitres de l’atelier contiennent les explications, le code et les commandes d’entraînement et de replay.

## Démarrer sous Linux

Depuis la racine du dépôt, ouvrez le dossier du laboratoire et préparez l’environnement Python.

```bash
cd content/Projet/remises/darwin/laboratoire
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy "gymnasium[mujoco]"
```

Après avoir suivi le chapitre, placez-vous dans le dossier de l’exercice et lancez `python test_exercice.py`. Voici un exemple pour le premier exercice.

```bash
cd exercice_01
python test_exercice.py
python training.py --generations 100 --output essai1
python replay.py 100 --output essai1
```

Le dossier `essai1/` contient `scores.csv` et les meilleurs génomes sauvegardés. Utilisez un nouveau dossier pour chaque essai. La fenêtre du replay nécessite un affichage graphique.

## Organisation du projet

- `atelier/` contient l’index du laboratoire et les trois chapitres Hugo.
- `laboratoire/` contient les scripts et les génomes de départ pour les exercices.
- `reference_enseignant/` contient les corrigés complets des trois exercices.
- `simulation/` contient les expériences de recherche de DARWIN.
- `notes-de-cours.md` et `veille-technologique.md` présentent les concepts et les références.

Les exercices 1 et 2 utilisent le temps de survie comme fitness. Le bonus y ajoute le déplacement et une pénalité de terminaison. Pour interpréter les résultats, comparez la durée et le déplacement et observez le mouvement en replay.
