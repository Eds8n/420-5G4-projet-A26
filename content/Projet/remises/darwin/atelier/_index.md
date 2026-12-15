+++
title = "Laboratoire pratique"
weight = 3
+++

# Introduction à la neuroévolution avec DARWIN

Dans ce laboratoire, on va essayer de faire évoluer un humanoïde virtuel. Dans le premier exercice, le robot commence avec des paramètres aléatoires. Dans les deux suivants, on utilise des génomes préentraînés pour continuer son apprentissage.

## Objectifs

- Construire une nouvelle génération avec un algorithme génétique.
- Programmer un réseau neuronal capable de contrôler un humanoïde.
- Définir une fonction fitness et observer ses effets.
- Comparer les résultats et visualiser les génomes sauvegardés.

## Prérequis et durée

Bases en Python, programmation orientée objet, tableaux NumPy et lecture des notes de cours. Prévoyez environ **2 h 40**, selon le temps de calcul et votre progression.

## Installation

Depuis le dossier `laboratoire`, sous Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy "gymnasium[mujoco]"
```

NumPy permet de manipuler les tableaux et les matrices. Gymnasium fournit l'environnement Humanoid-v5 et MuJoCo simule les mouvements et les collisions.

```bash
python -c "import gymnasium as gym; env = gym.make('Humanoid-v5'); print(env.observation_space.shape, env.action_space.shape); env.close()"
```

Résultat attendu : `(348,) (17,)`.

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
        training.py           # À compléter
        replay.py
        test_exercice.py
        genomes/depart.npy
```

Chaque exercice est indépendant. Les génomes préentraînés des exercices 2 et 3 sont fournis dans leurs dossiers `genomes/`. Le premier exercice n'en a pas besoin.

Dans le fichier demandé, remplacez les instructions `raise NotImplementedError("À compléter")` par le code présenté dans le chapitre. Conservez les signatures et les imports. Prenez le temps de comprendre les commentaires avant de lancer `test_exercice.py`, qui permet de vérifier certaines fonctionnalités de votre code.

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

## Les trois chapitres

- [Chapitre 1 — Évolution génétique](atelier_chapitre1/)
- [Chapitre 2 — Réseau neuronal](atelier_chapitre2/)
- [Chapitre 3 — Entraînement](atelier_chapitre3/)

Les schémas sont des illustrations pédagogiques générées avec l'aide de l'IA.
