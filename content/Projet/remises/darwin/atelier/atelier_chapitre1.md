+++
title = "Chapitre 1 — Évolution génétique"
weight = 1
+++

Dans cet exercice, on va construire `evolution.py`. Le réseau neuronal et la simulation sont déjà fournis. Le but est de faire survivre le robot le plus longtemps possible. La fitness vaut `100 * duration`.

![Cycle génétique](../../images/algorithme-genetique.png)

### Avant de commencer

Ouvrez `evolution.py`. Complétez `select_parents()`, `crossover()`, `mutate()` et `next_generation()` dans la classe `GeneticAlgorithm`, en gardant leur indentation. Le constructeur et la création d’un génome aléatoire sont déjà fournis. NumPy est déjà importé sous le nom `np`.

### 1. Initialiser les paramètres

Le constructeur `__init__()` est déjà fourni. Lisez le code ci-dessous pour voir comment les paramètres de l’algorithme sont enregistrés.

```python
def __init__(
    self,
    population_size=100,
    mutation_rate=0.02,
    mutation_strength=0.02,
    elite_count=5,
    random_rate=0.10,
    crossover_rate=0.20
):
    # Enregistrer les paramètres pour les autres méthodes.
    self.population_size = population_size
    self.mutation_rate = mutation_rate
    self.mutation_strength = mutation_strength
    self.elite_count = elite_count
    self.random_rate = random_rate
    self.crossover_rate = crossover_rate
```

Les valeurs du constructeur sont les valeurs par défaut. `training.py` peut les remplacer.

| Paramètre | Valeur par défaut | Valeur utilisée par training.py |
|---|---:|---:|
| population_size | 100 | 30 |
| mutation_rate | 0.02 | 0.05 |
| mutation_strength | 0.02 | 0.03 |
| elite_count | 5 | 2 |
| random_rate | 0.10 | 0.10 |
| crossover_rate | 0.20 | 0.20 |

Le code original reste le même. C’est `training.py` qui passe certains paramètres au constructeur. Par exemple, `--mutation-rate 0.10` change le taux utilisé pendant un essai, sans modifier le fichier `evolution.py`.

### 2. Sélectionner les parents

Complétez `select_parents` avec le code suivant.

```python
def select_parents(self, population, scores):

    # Trier les indices par score, puis inverser avec [::-1].
    indices = np.argsort(scores)[::-1]

    # Garder 20 % des individus, avec au moins deux parents.
    parent_count = max(
        2, int(self.population_size * 0.2)
    )

    # [:parent_count] prend les premiers indices (fin exclue).
    # Copier les génomes pour ne pas modifier les originaux.
    return [
        population[i].copy()
        for i in indices[:parent_count]
    ]
```

**À essayer :** avec 30 individus, combien de parents obtient-on ? Que faut-il changer pour en sélectionner 50 % ?

![Croisement](../../images/croisement.png)

### 3. Croiser deux génomes

Complétez `crossover` avec le code suivant.

```python
def crossover(self, parent_a, parent_b):

    # Créer un masque True/False : une chance sur deux par gène.
    mask = np.random.rand(len(parent_a)) < 0.5

    # True : prendre le gène de A. False : prendre celui de B.
    return np.where(mask, parent_a, parent_b)
```

Le masque choisit l’origine de chaque gène. Le `crossover_rate`, lui, décide si on effectue un croisement.

![Mutation](../../images/mutation.png)

### 4. Modifier les gènes

Complétez `mutate` avec le code suivant.

```python
def mutate(self, genome):

    # Travailler sur une copie pour ne pas modifier le parent.
    genome = genome.copy()

    # Choisir au hasard les gènes à modifier selon le taux de mutation.
    mask = (
        np.random.rand(len(genome))
        < self.mutation_rate
    )

    # np.sum(mask) compte les gènes sélectionnés.
    # += ajoute une variation à chacun, sans remplacer les autres.
    genome[mask] += np.random.normal(
        0,
        self.mutation_strength,
        size=np.sum(mask)
    )

    return genome
```

Le taux de mutation détermine quels gènes peuvent changer. L’intensité détermine l’ampleur des variations.

### 5. Créer un génome aléatoire

La méthode `create_random_genome()` est déjà fournie. Elle crée des génomes aléatoires pour introduire de nouveaux individus dans la population.

```python
def create_random_genome(self, genome_size):

    # Créer des valeurs aléatoires autour de zéro, de faible amplitude.
    return np.random.randn(genome_size) * 0.05
```

Ces nouveaux individus permettent d’explorer d’autres comportements.

![Élitisme](../../images/elitisme.png)

### 6. Construire la génération suivante

Complétez `next_generation` avec le code suivant.

```python
def next_generation(self, population, scores):

    # Récupérer les meilleurs individus de la génération actuelle.
    parents = self.select_parents(population, scores)

    # Compter les gènes du premier individu (indice 0).
    genome_size = len(population[0])

    # Réserver des places pour les nouveaux individus aléatoires.
    random_count = int(
        self.population_size * self.random_rate
    )

    # Conserver les meilleurs parents sans mutation (les élites).
    new_population = [
        parent.copy()
        for parent in parents[:self.elite_count]
    ]

    # Remplir la population en gardant les places réservées.
    while len(new_population) < (
        self.population_size - random_count
    ):

        # Choisir deux parents différents (replace=False).
        a, b = np.random.choice(
            len(parents),
            size=2,
            replace=False
        )

        # Croiser les parents selon la probabilité de croisement.
        if np.random.rand() < self.crossover_rate:

            child = self.crossover(
                parents[a],
                parents[b]
            )

        else:

            # Sinon, partir d’une copie du premier parent.
            child = parents[a].copy()

        # Muter le descendant, puis l’ajouter à la population.
        child = self.mutate(child)

        new_population.append(child)

    # Remplir les places restantes avec des génomes aléatoires.
    # _ : le numéro de répétition ne nous sert pas.
    for _ in range(random_count):

        new_population.append(
            self.create_random_genome(genome_size)
        )

    # Retourner la génération complète.
    return new_population
```

Avec les paramètres du laboratoire : 2 élites + 25 descendants + 3 individus aléatoires = 30 individus.

**À vérifier :** les élites passent-elles dans la méthode `mutate()` ?

### 7. Tester et entraîner

Depuis `laboratoire/` :

```bash
cd exercice_01
python test_exercice.py
python -u training.py --generations 100 --population 30 --mutation-rate 0.05 --seed 42 --output essai1
```

Le test vérifie notamment la sélection, la mutation, le croisement et la conservation des élites. Si un test échoue, corrigez votre code avant de lancer l'entraînement.

### 8. Observer l'évolution

```bash
python replay.py 1 --output essai1
python replay.py 50 --output essai1
python replay.py 100 --output essai1
```

Chaque commande joue un essai, puis ferme le simulateur. La génération 1 représente le meilleur individu de la population initiale.

**Expérimentation :** si le temps le permet, relancez avec `--mutation-rate 0.10 --output essai_mutation10` en gardant les autres paramètres identiques. Comparez les résultats.

**Questions :** pourquoi conserver les élites ? Une mutation améliore-t-elle toujours un individu ? La meilleure fitness et la moyenne évoluent-elles de la même manière ?
