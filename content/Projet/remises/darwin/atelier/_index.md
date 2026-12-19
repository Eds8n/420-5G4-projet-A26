+++
title = "Laboratoire pratique"
weight = 3
+++

# Introduction à la neuroévolution avec DARWIN

Dans ce laboratoire, on fait évoluer le contrôleur d’un humanoïde virtuel. L’exercice 1 part d’une population aléatoire et l’exercice 2 utilise un génome préentraîné. L’exercice 3 est un bonus qui montre comment relier le réseau neuronal au simulateur et mesurer les effets d’une fonction fitness.

## Objectifs

- Construire une nouvelle génération avec un algorithme génétique.
- Programmer un réseau neuronal capable de contrôler un humanoïde.
- Comparer les résultats et visualiser les génomes sauvegardés.
- Dans le bonus, suivre une boucle d’évaluation et observer l’effet d’un changement de fitness.

## Prérequis et durée

Bases en Python, programmation orientée objet, tableaux NumPy et lecture des notes de cours. Prévoyez **2 à 3 heures pour les exercices 1 et 2**, selon le temps de calcul et votre progression. Comptez environ **30 minutes** pour le bonus facultatif.

## Installation

Depuis le dossier `laboratoire/`, préparez l’environnement Python sous Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy "gymnasium[mujoco]"
```

NumPy permet de manipuler les tableaux et les matrices. Gymnasium fournit l'environnement Humanoid-v5 et MuJoCo simule les mouvements et les collisions.

```bash
python -c "import gymnasium as gym; env = gym.make('Humanoid-v5'); print(env.observation_space.shape, env.action_space.shape); env.close()"
```

La commande doit afficher `(348,) (17,)`. L’entraînement et les tests fonctionnent dans le terminal. Le replay ouvre une fenêtre graphique.

## Organisation des fichiers

```text
laboratoire/
    exercice_01/
        evolution.py          # À compléter
        neural_network.py
        training.py
        replay.py
        test_exercice.py
    exercice_02/
        evolution.py
        neural_network.py     # À compléter
        training.py
        replay.py
        test_exercice.py
        genomes/depart.npy
    exercice_03/
        evolution.py
        neural_network.py
        training.py           # Deux fonctions guidées
        replay.py
        test_exercice.py
        genomes/depart.npy
```

Chaque exercice est indépendant. Les génomes préentraînés des exercices 2 et 3 se trouvent dans leurs dossiers `genomes/`. L’exercice 1 initialise sa propre population.

Dans les exercices 1 et 2, complétez les méthodes indiquées dans le chapitre en gardant les imports, les signatures et l’indentation. Dans le bonus, copiez les deux fonctions fournies dans `training.py` et suivez leur explication pour comprendre l’évaluation. Lancez `python test_exercice.py` depuis le dossier de l’exercice avant d’entraîner la population.

## Lire les résultats

Chaque entraînement sauvegarde un fichier `scores.csv` et le meilleur génome de chaque génération dans le dossier indiqué par `--output`.

| Colonne | Signification |
|---|---|
| generation | Numéro de génération |
| fitness | Score du meilleur individu |
| fitness_moyenne | Moyenne des scores de la population |
| survie_s | Durée de simulation du meilleur individu |
| distance_m | Déplacement signé sur l'axe X du meilleur individu |

Un entraînement de 100 générations avec 30 individus représente 3 000 évaluations. La graine de l'évolution est fixée par `--seed 42` par défaut, et chaque simulation redémarre avec la graine 42. Cela facilite la reproduction des résultats dans les mêmes conditions logicielles.

Une amélioration n'est pas garantie. Le meilleur score peut stagner, et une longue survie ne veut pas forcément dire que le robot garde une posture stable.

Si un dossier de résultats existe déjà, choisissez un nouveau nom avec `--output`.

## Exercices et bonus

- [Chapitre 1 — Évolution génétique](atelier_chapitre1/)
- [Chapitre 2 — Réseau neuronal](atelier_chapitre2/)
- [Exercice 3 (bonus) — Du réseau à l’entraînement](atelier_chapitre3/)

Les schémas sont des illustrations pédagogiques générées avec l'aide de l'IA.
