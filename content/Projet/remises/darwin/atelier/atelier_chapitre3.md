+++
title = "Exercice 3 (bonus) — Du réseau à l’entraînement"
weight = 3
+++

**Exercice facultatif · Environ 30 minutes**

Dans les exercices précédents, vous avez travaillé sur l’algorithme génétique et le réseau neuronal. Ici, vous allez voir comment le réseau contrôle le corps simulé et comment l’entraînement utilise le résultat de chaque essai pour choisir les individus à reproduire.

Ouvrez `laboratoire/exercice_03/training.py` et copiez les deux fonctions fournies ci-dessous à la place de leurs versions à compléter. Lisez les explications au fur et à mesure, puis lancez un court entraînement pour observer l’effet d’un changement de fitness.

## 1. Calculer la fitness

```python
def calculate_fitness(duration, distance, terminated):
    survival_score = 100 * duration
    distance_score = 50 * distance
    penalty = 50 * int(terminated)
    return survival_score + distance_score - penalty
```

La **fitness** donne un score au comportement observé pendant un essai. L’algorithme génétique se sert de ce score pour comparer les individus d’une même génération.

| Mesure | Effet sur le score |
|---|---|
| `duration` | Chaque seconde passée dans la simulation rapporte 100 points. |
| `distance` | Chaque mètre vers l’avant rapporte 50 points. Le recul donne une distance négative et réduit le score. |
| `terminated` | Si l’environnement termine l’épisode, par exemple quand le robot tombe, on enlève 50 points. En Python, `int(True)` vaut 1 et `int(False)` vaut 0. |

Un robot qui survit 3 secondes, avance de 2 mètres et tombe obtient **350 points** (`100 × 3 + 50 × 2 − 50`). Cette formule évalue la durée et le déplacement. Pour voir si le robot marche, il faut aussi observer comment il bouge.

## 2. Relier le réseau au corps simulé

La fonction `evaluate()` fait **un essai avec un seul génome**. Voici la version complète.

```python
def evaluate(env, brain, genome, max_steps=667):
    brain.set_genome(genome)
    observation, _ = env.reset(seed=42)
    initial_x = float(env.unwrapped.data.qpos[0])
    low, high = env.action_space.low, env.action_space.high

    for step in range(1, max_steps + 1):
        output = brain.forward(observation)
        action = low + (output + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            break

    duration = step * env.unwrapped.dt
    distance = float(env.unwrapped.data.qpos[0]) - initial_x
    return calculate_fitness(duration, distance, terminated), duration, distance
```

### Avant la boucle · Préparer l’essai

- **`brain.set_genome(genome)`** charge les poids et les biais de l’individu à tester. Le réseau utilise ces paramètres pendant tout l’essai.
- **`env.reset(seed=42)`** ramène le robot dans des conditions de départ comparables et renvoie la première observation. C’est elle que le réseau reçoit avant sa première décision.
- **`initial_x`** garde la position de départ sur l’axe avant-arrière. **`low` et `high`** donnent les bornes des commandes acceptées par le simulateur.

### Dans la boucle · Décider, agir et observer

1. **`brain.forward(observation)`** lit l’état courant, par exemple la position et la vitesse des articulations. Le réseau renvoie une commande brute par actionneur.
2. **`action = low + (output + 1) * (high - low) / 2`** adapte les sorties du réseau aux bornes des actionneurs. Avec un actionneur borné entre −0,4 et 0,4, une sortie de −1 devient −0,4, une sortie de 0 devient 0 et une sortie de 1 devient 0,4.
3. **`env.step(action)`** transmet ces commandes à la simulation. Le moteur physique calcule le mouvement et renvoie une nouvelle observation. C’est cette nouvelle observation qui alimente le réseau au tour suivant.
4. **`break`** arrête la boucle quand l’environnement termine l’épisode (`terminated`) ou quand Gymnasium l’interrompt, par exemple à une limite de temps (`truncated`). La boucle s’arrête aussi après `max_steps` si elle arrive au bout des itérations.

### Après la boucle · Mesurer et noter l’essai

- **`duration = step * env.unwrapped.dt`** multiplie le nombre d’étapes par la durée d’une étape pour obtenir le temps simulé en secondes.
- **`distance = position_finale - initial_x`** donne le déplacement sur l’axe X. Le résultat est positif si le robot finit devant sa position de départ.
- **`return`** transmet trois valeurs à la boucle d’entraînement : la fitness, la durée et la distance. La pénalité de fitness dépend de `terminated`. Une troncature par limite de temps n’entraîne pas cette pénalité.

## 3. Comprendre la boucle d’entraînement fournie

Dans `main()`, le programme prépare une population à partir du génome de départ et de variantes mutées. À chaque génération, il appelle `evaluate()` pour chacun des individus. Il sauvegarde le meilleur génome de la génération et écrit les mesures dans `scores.csv`. Il donne ensuite les scores à l’algorithme génétique pour produire la population suivante.

| Réglage | Effet dans cet atelier |
|---|---|
| `--genome genomes/depart.npy` | Choisit le génome qui sert de point de départ. |
| `--population 10` et `--generations 5` | Évaluent 10 individus par génération pendant 5 générations, soit 50 essais. |
| `--mutation-rate 0.05` | Donne à chaque gène 5 % de chances de changer lors d’une mutation. |
| `--seed 42` | Fixe le hasard de l’algorithme génétique. La graine de l’environnement est réglée séparément dans `evaluate()`. |
| `--output bonus_a` | Choisit le dossier des résultats. Utilisez un dossier neuf pour chaque essai. |

## 4. Faire une courte expérience

Avec l’environnement Python du laboratoire activé, exécutez ces commandes depuis `laboratoire/`.

```bash
cd exercice_03
python test_exercice.py
python training.py --generations 5 --population 10 --mutation-rate 0.05 --seed 42 --genome genomes/depart.npy --output bonus_a
```

Dans `calculate_fitness()`, passez le coefficient de distance de **50 à 150**. Gardez les autres réglages pour comparer l’effet de ce seul changement.

```bash
python training.py --generations 5 --population 10 --mutation-rate 0.05 --seed 42 --genome genomes/depart.npy --output bonus_b
```

Dans les deux fichiers `scores.csv`, comparez `survie_s` et `distance_m` à la cinquième génération. Si vous avez un affichage graphique, regardez aussi les deux meilleurs individus de cette génération.

```bash
python replay.py 5 --output bonus_a
python replay.py 5 --output bonus_b
```

**Question.** Le robot se déplace-t-il davantage avec le coefficient de 150 ? Dans le replay, qu’est-ce qui vous permettrait de reconnaître un pas contrôlé ?

### Corrigé de l’observation

À comportement identique, l’essai avec le coefficient de 150 accorde plus de points au déplacement vers l’avant. Un score plus élevé peut donc accompagner exactement la même durée et la même distance. Si les deux essais aboutissent au même mouvement, c’est une réponse valide. Pour reconnaître un pas contrôlé, cherchez un pied qui se lève, se repose plus loin, puis reprend le poids du corps pendant que le robot garde son équilibre.
