+++
title = "Chapitre 3 — Entraînement"
weight = 3
+++

Dans les chapitres précédents, nous avons construit un algorithme génétique et un réseau neuronal. Nous allons maintenant les utiliser ensemble pour entraîner notre humanoïde.

L'objectif est d'améliorer sa capacité à rester debout et à se déplacer vers l'avant.

![Neuroévolution](../../images/neuroevolution.png)

### 1. Calculer la fitness

La fonction fitness permet d'évaluer les performances d'un individu. Dans les exercices précédents, nous récompensions uniquement le temps de survie. Nous allons maintenant prendre en compte le déplacement du robot.

Ouvrez `training.py` et complétez la méthode `calculate_fitness` avec le code suivant.

```python
def calculate_fitness(duration, distance, terminated):
    # Récompenser chaque seconde de survie.
    survival_score = 100 * duration

    # Récompenser le déplacement vers l'avant.
    distance_score = 50 * distance

    # Appliquer une pénalité si la simulation
    # se termine prématurément.
    penalty = 50 * int(terminated)

    return survival_score + distance_score - penalty
```

La valeur `terminated` est un booléen. Sa conversion en entier donne `1` si elle est vraie et `0` si elle est fausse.

Par exemple, un robot qui survit pendant 3 secondes, avance de 2 mètres et tombe obtient un score de :

`100 × 3 + 50 × 2 - 50 = 350`

### 2. Évaluer un individu

La fonction `evaluate` permet de tester un génome dans le simulateur et de calculer sa fitness.

```python
def evaluate(env, brain, genome, max_steps=667):
    # Charger les poids et les biais du réseau neuronal.
    brain.set_genome(genome)

    # Réinitialiser la simulation dans les mêmes conditions.
    observation, _ = env.reset(seed=42)

    # Enregistrer la position initiale sur l'axe X.
    initial_x = float(env.unwrapped.data.qpos[0])

    # Récupérer les limites des commandes des moteurs.
    low, high = env.action_space.low, env.action_space.high

    for step in range(1, max_steps + 1):

        # Le réseau analyse les observations
        # et produit les commandes des moteurs.
        output = brain.forward(observation)

        # Adapter les valeurs entre -1 et 1
        # aux limites acceptées par les moteurs.
        action = low + (output + 1) * (high - low) / 2

        # Exécuter les commandes dans le simulateur
        # et récupérer les nouvelles observations.
        observation, _, terminated, truncated, _ = env.step(action)

        # Arrêter si la simulation est terminée.
        if terminated or truncated:
            break

    # Convertir le nombre d'étapes en secondes.
    duration = step * env.unwrapped.dt

    # Calculer le déplacement sur l'axe X.
    distance = float(env.unwrapped.data.qpos[0]) - initial_x

    # Retourner la fitness et les performances du robot.
    return calculate_fitness(duration, distance, terminated), duration, distance
```

Chaque individu est évalué dans les mêmes conditions afin de pouvoir comparer ses performances avec celles des autres individus.

### 3. Entraîner la population

Dans la fonction `main()`, une boucle permet d'évaluer la population, de sauvegarder le meilleur individu et de créer la génération suivante.

Voici les instructions principales de cette boucle.

```python
for generation in range(1, args.generations + 1):

    # Évaluer tous les génomes de la population.
    results = np.array([
        evaluate(env, brain, genome)
        for genome in population
    ])

    # La première colonne contient les scores de fitness.
    scores = results[:, 0]

    # argmax() retourne l'indice du meilleur score.
    best = int(np.argmax(scores))

    # Récupérer les performances du meilleur individu.
    score, duration, distance = results[best]

    # Sauvegarder son génome dans un fichier .npy.
    np.save(
        args.output / f'generation_{generation:03d}.npy',
        population[best]
    )

    # Enregistrer les résultats dans le fichier CSV.
    writer.writerow([
        generation,
        score,
        scores.mean(),
        duration,
        distance
    ])

    f.flush()

    # Afficher les performances de la génération.
    print(
        f'G{generation:03d} | fitness {score:.2f} | '
        f'moyenne {scores.mean():.2f} | '
        f'survie {duration:.3f}s | '
        f'distance {distance:.3f}m',
        flush=True
    )

    # Utiliser l'algorithme génétique pour créer
    # une nouvelle population.
    if generation < args.generations:
        population = ga.next_generation(population, scores)
```

Le réseau neuronal contrôle les mouvements du robot, tandis que l'algorithme génétique modifie ses paramètres au fil des générations.

### 4. Tester et observer le modèle de départ

Depuis le dossier `laboratoire/`, avec votre environnement virtuel activé :

```bash
cd exercice_03

python test_exercice.py

python replay.py --genome genomes/depart.npy
```

Le génome fourni provient d'un entraînement précédent de DARWIN. Il permet de commencer avec un robot ayant déjà développé une capacité de déplacement.

### 5. Lancer l'entraînement

```bash
python -u training.py --generations 100 --genome genomes/depart.npy --output essai1
```

À chaque génération, le programme affiche la meilleure fitness, la fitness moyenne de la population, le temps de survie et la distance parcourue par le meilleur individu.

Une fois l'entraînement terminé, observez les générations suivantes.

```bash
python replay.py 1 --output essai1

python replay.py 50 --output essai1

python replay.py 100 --output essai1
```

Comparez les mouvements du robot, son temps de survie et son déplacement.

### 6. Modifier la fonction fitness

Essayez maintenant de modifier le coefficient associé à la distance dans `calculate_fitness`.

```python
return 100 * duration + 150 * distance - 50 * int(terminated)
```

Relancez l'entraînement pour observer l'influence de cette modification.

```bash
python -u training.py --generations 100 --genome genomes/depart.npy --output essai2
```

**Questions :**

- Le robot se déplace-t-il davantage après l'entraînement ?
- Une meilleure fitness signifie-t-elle nécessairement que le robot marche correctement ?
- Que se passe-t-il lorsqu'on récompense davantage la distance que la survie ?

La fonction fitness influence directement le comportement que l'algorithme génétique cherche à développer. Il est donc important de choisir des critères adaptés à notre objectif.
