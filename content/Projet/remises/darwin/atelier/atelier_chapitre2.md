+++
title = "Chapitre 2 — Réseau neuronal"
weight = 2
+++

On va maintenant construire `neural_network.py`, le cerveau du robot. Il reçoit 348 observations, les transforme avec 16 neurones cachés et produit 17 commandes. On utilise le réseau original de DARWIN, sans mémoire récurrente.

![Réseau neuronal](../../images/reseau-neuronal.png)

Ouvrez `neural_network.py` et complétez `__init__()`, `forward()` et `get_genome()` dans la classe `NeuralNetwork`. La méthode `set_genome()` est déjà fournie et son fonctionnement est expliqué à l’étape 4.

### 1. Initialiser le réseau

Dans la classe, complétez la méthode `__init__` avec le code suivant. Gardez son indentation à l’intérieur de la classe.

```python
def __init__(self, input_size, output_size, hidden_size=16):
    # Garder les dimensions du réseau.
    self.input_size = input_size
    self.hidden_size = hidden_size
    self.output_size = output_size

    # Poids aléatoires entre les entrées et la couche cachée.
    self.w1 = np.random.randn(
        input_size, hidden_size
    ) * 0.05

    # Poids entre la couche cachée et les sorties.
    self.w2 = np.random.randn(
        hidden_size, output_size
    ) * 0.05

    # Les biais commencent à zéro.
    self.b1 = np.zeros(hidden_size)
    self.b2 = np.zeros(output_size)
```

Les poids et les biais sont les paramètres que l’algorithme génétique va modifier.

| Paramètre | Forme | Nombre de valeurs |
|---|---|---:|
| w1 | (348, 16) | 5568 |
| b1 | (16,) | 16 |
| w2 | (16, 17) | 272 |
| b2 | (17,) | 17 |
| Total | | 5873 |

### 2. Prendre une décision

Dans la classe, complétez la méthode `forward` avec le code suivant. Gardez son indentation à l’intérieur de la classe.

```python
def forward(self, observation):
    # tanh ramène les observations entre -1 et 1.
    observation = np.tanh(observation)

    # @ combine les observations et les poids (produit matriciel).
    # On ajoute les biais, puis on applique tanh.
    hidden = np.tanh(
        observation @ self.w1 + self.b1
    )

    # Même calcul pour obtenir les 17 commandes des moteurs.
    output = np.tanh(
        hidden @ self.w2 + self.b2
    )

    return output
```

Le réseau renvoie 17 valeurs entre -1 et 1. Le simulateur les convertit ensuite vers les limites des moteurs.

![Neuroévolution](../../images/neuroevolution.png)

### 3. Extraire le génome

Dans la classe, complétez la méthode `get_genome` avec le code suivant. Gardez son indentation à l’intérieur de la classe.

```python
def get_genome(self):
    # flatten() transforme une matrice en tableau à une dimension.
    # concatenate() rassemble les poids et biais dans un seul génome.
    return np.concatenate([
        self.w1.flatten(),
        self.b1,
        self.w2.flatten(),
        self.b2
    ])
```

Par exemple, `[[1, 2], [3, 4]]` devient `[1, 2, 3, 4]` avec `flatten()`. Gardez toujours l’ordre `w1`, `b1`, `w2`, `b2`.

### 4. Reconstruire le réseau

Voici le code de `set_genome()` déjà présent dans `neural_network.py`. Suivez les découpages pour voir comment le génome est reconstruit en poids et en biais.

```python
def set_genome(self, genome):
    # Convertir le génome en tableau NumPy de nombres décimaux.
    genome = np.asarray(genome, dtype=float)


    # Vérifier que le génome contient le bon nombre de valeurs.

    if genome.size != self.get_genome().size:
        raise ValueError("Taille du génome incorrecte")

    # Commencer au premier gène.
    start = 0

    # Découper les poids w1 : start inclus, end exclu.
    # reshape() redonne la forme de la matrice.
    end = start + self.input_size * self.hidden_size
    self.w1 = genome[start:end].reshape(
        self.input_size, self.hidden_size
    )

    # Passer au bloc suivant : les biais b1.
    start = end
    end = start + self.hidden_size
    self.b1 = genome[start:end]

    # Récupérer les poids w2 et reconstruire leur matrice.
    start = end
    end = start + self.hidden_size * self.output_size
    self.w2 = genome[start:end].reshape(
        self.hidden_size, self.output_size
    )

    # Récupérer toutes les valeurs restantes pour b2.
    start = end
    self.b2 = genome[start:].copy()
```

Le génome est découpé en quatre blocs, dans le même ordre que `get_genome()`.

| Paramètre | Indices du génome (fin exclue) |
|---|---|
| w1 | 0:5568 |
| b1 | 5568:5584 |
| w2 | 5584:5856 |
| b2 | 5856:5873 |

Cette méthode fait l’inverse de `get_genome()`. Elle permet de charger le cerveau d’un robot déjà entraîné.

### 5. Tester et observer le modèle de départ

Depuis le dossier `laboratoire/` (avec votre environnement virtuel activé) :

```bash
cd exercice_02
python test_exercice.py
python replay.py --genome genomes/depart.npy
```

Les tests vérifient les 17 sorties, les 5 873 paramètres et la reconstruction du réseau. Le génome fourni provient de DARWIN Foundation 002F, génération 500 (champion d'équilibre). Il n'a pas été appris par votre code pendant cet exercice.

**À essayer :** dans un terminal Python, créez `NeuralNetwork(348, 17)` après avoir importé la classe. Affichez `brain.get_genome().shape` si votre variable se nomme `brain`. Vous devriez obtenir `(5873,)`.

### 6. Poursuivre l'entraînement

```bash
python -u training.py --generations 100 --population 30 --mutation-rate 0.05 --seed 42 --genome genomes/depart.npy --output essai1
```

Le génome de départ et ses variantes mutées constituent la population initiale. Les générations suivantes sont produites par l'algorithme génétique fourni.

```bash
python replay.py 1 --output essai1
python replay.py 50 --output essai1
python replay.py 100 --output essai1
```

| Génération | Fitness | Survie (s) | Distance (m) | Comportement observé |
|---|---|---|---|---|
| Départ | — | | | |
| 1 | | | | |
| 50 | | | | |
| 100 | | | | |

**Questions :** quelle est la différence entre le rôle du réseau neuronal et celui de l'algorithme génétique ? Pourquoi faut-il conserver l'ordre des paramètres dans le génome ? Le modèle préentraîné est-il toujours amélioré après 100 générations ?

### 7. Observer la stagnation

Même après 100 générations, il est possible que le robot conserve le même comportement et que son meilleur score ne change plus. C'est ce qu'on appelle la **stagnation**.

Pour observer l'influence du taux de mutation, relancez l'entraînement avec deux valeurs différentes :

```bash
# Taux de mutation de 1 %
python -u training.py --generations 100 --genome genomes/depart.npy --mutation-rate 0.01 --output mutation_01

# Taux de mutation de 20 %
python -u training.py --generations 100 --genome genomes/depart.npy --mutation-rate 0.20 --output mutation_20
```

Comparez les résultats avec ceux de l'entraînement précédent.

**Questions :**

- Le meilleur score a-t-il augmenté ?
- Quelle différence observez-vous dans la fitness moyenne ?
- Augmenter le taux de mutation permet-il nécessairement d'améliorer le robot ?