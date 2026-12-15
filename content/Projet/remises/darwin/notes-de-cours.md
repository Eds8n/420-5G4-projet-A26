+++
title = "Notes de cours"
weight = 1
+++

# Les algorithmes génétiques et la neuroévolution

## Introduction

L'idée derrière mon projet DARWIN est assez simple : est-ce qu'un robot peut apprendre à marcher sans qu'on lui explique comment faire ? Pour essayer d'y arriver, j'utilise un réseau neuronal pour contrôler les mouvements du robot et un algorithme génétique pour faire évoluer ce réseau. C'est ce qu'on appelle la **neuroévolution**.

Dans ces notes, on va voir comment créer une nouvelle génération, comment le réseau neuronal prend ses décisions et comment on peut évaluer les performances du robot.

![Neuroévolution](../images/neuroevolution.png)

*Les schémas de ce cours sont des illustrations pédagogiques générées avec l’aide de l’IA. Ils simplifient les concepts et ne représentent pas des mesures expérimentales.*

Pour un exemple de recherche en neuroévolution, voir [Stanley et Miikkulainen (2002)](https://pubmed.ncbi.nlm.nih.gov/12180173/). Leur méthode NEAT fait aussi évoluer la structure du réseau, contrairement à notre architecture initiale fixe.

## 1. Les algorithmes génétiques

Pour approfondir les principes de sélection, de croisement, de mutation et d’élitisme : [Charles Fleurent, Algorithmes génétiques (Accromath, 2019)](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/).

Imaginons qu'on a 100 robots qui essaient de rester debout. Certains tombent presque immédiatement, tandis que d'autres tiennent quelques secondes. L'idée est de partir des meilleurs pour créer de nouveaux individus, puis de recommencer.

![Cycle génétique](../images/algorithme-genetique.png)

| Terme | Définition |
|---|---|
| Individu | Une solution possible, ici un contrôleur du robot. |
| Population | Ensemble des individus. |
| Génome | Tableau des paramètres d'un individu. |
| Gène | Une valeur de ce tableau. |
| Fitness | Score permettant de comparer les individus. |
| Génération | Un cycle d'évaluation et de reproduction. |

Les exemples suivants utilisent NumPy. Ils illustrent les opérations de l'algorithme indépendamment de la simulation.

### La sélection

Nous voulons retrouver les deux meilleurs individus parmi cinq robots. Pour cela, nous allons trier leurs scores.

```python
import numpy as np

scores = np.array([150, 450, 300, 100, 400])

# Trier les indices du meilleur score au moins bon
indices = np.argsort(scores)[::-1]

# Garder les indices des deux meilleurs individus
parents = indices[:2]
print(parents)  # [1 4]
```

`np.argsort()` retourne les indices des scores dans l'ordre croissant. `[::-1]` inverse cet ordre. Nous conservons les indices plutôt que les scores pour pouvoir retrouver les génomes correspondants.

Dans DARWIN, une version de l'algorithme sélectionne les 20 % meilleurs individus comme parents.

### Le croisement

Le croisement combine les gènes de deux parents. Chaque gène de l'enfant peut provenir de l'un ou de l'autre.

![Croisement](../images/croisement.png)

```python
parent_a = np.array([1., 2., 3., 4.])
parent_b = np.array([5., 6., 7., 8.])

# Choisir aléatoirement un parent pour chaque gène
mask = np.random.rand(len(parent_a)) < 0.5

# True : parent A ; False : parent B
enfant = np.where(mask, parent_a, parent_b)
```

Le masque contient des booléens. `np.where()` utilise ces booléens pour choisir les valeurs. Un enfant possible est `[1., 6., 3., 8.]`. Le résultat varie à chaque tirage.

### La mutation

Si nous reproduisons toujours les mêmes génomes, nous risquons de ne plus découvrir de nouvelles solutions. La mutation introduit de petites variations aléatoires.

![Mutation](../images/mutation.png)

```python
mutation_rate = 0.02
mutation_strength = 0.02

genome = enfant.copy()

# Sélectionner les gènes à modifier
mask = np.random.rand(len(genome)) < mutation_rate

# Ajouter une variation aléatoire aux gènes sélectionnés
genome[mask] += np.random.normal(
    0, mutation_strength, size=np.sum(mask)
)
```

Le taux de mutation représente la probabilité de modifier chaque gène. Ici, elle est de 2 %. L'intensité de mutation représente l'écart type des variations ajoutées. `np.sum(mask)` donne le nombre de gènes sélectionnés.

Nous utilisons `copy()` pour ne pas modifier le génome original. Une mutation peut améliorer ou détériorer le comportement ; c'est l'évaluation qui permettra de le savoir. Sur un petit génome, il est possible qu'aucun gène ne soit modifié.

### L'élitisme

Nous voulons protéger les meilleures solutions déjà trouvées. L'élitisme consiste à copier certains individus sans les modifier.

![Élitisme](../images/elitisme.png)

```python
# Exemple : population contient les génomes et scores leurs fitness
indices = np.argsort(scores)[::-1]
# Conserver les cinq meilleurs sans mutation
new_population = [population[i].copy() for i in indices[:5]]
```

Dans cet extrait, `population` contient les génomes et `scores` contient leurs scores dans le même ordre. `copy()` protège les génomes originaux des modifications ultérieures.

### Former une nouvelle génération

Une fois les élites conservées, nous choisissons des parents, créons des descendants par copie ou croisement, puis appliquons la mutation. Nous pouvons aussi ajouter quelques individus aléatoires pour maintenir la diversité.

C'est cette logique que nous allons compléter dans le premier atelier, dans `evolution.py`.

## 2. Les réseaux neuronaux

Le [cours de Google sur les réseaux de neurones](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr) présente les couches et les fonctions d’activation. Dans DARWIN, nous utilisons ces concepts, mais les paramètres sont optimisés par évolution plutôt que par rétropropagation.

L'algorithme génétique fait évoluer les individus, mais il ne décide pas directement comment le robot doit bouger. C'est le rôle du réseau neuronal.

![Réseau neuronal](../images/reseau-neuronal.png)

### Les entrées, les couches et les sorties

Dans l'architecture initiale de DARWIN, le réseau reçoit 348 valeurs d'observation, possède 16 neurones cachés et produit 17 commandes motrices. Les observations décrivent notamment la position, les vitesses et d'autres informations physiques du robot.

### Les poids et les biais

Un poids représente l'influence d'une entrée sur le calcul d'un neurone. Un biais permet d'ajuster ce calcul.

```python
# Exemple d'un neurone avec deux entrées
observation = np.array([0.5, -0.2])
poids = np.array([0.8, 0.3])
biais = 0.1

resultat = observation @ poids + biais
print(resultat)  # environ 0.44
```

L'opérateur `@` effectue ici un produit scalaire : `0.5 * 0.8 + (-0.2) * 0.3 + 0.1`. Avec plusieurs neurones, les poids sont représentés par une matrice.

### Initialiser le réseau

Voici un extrait simplifié de l'initialisation du réseau de DARWIN.

```python
# Poids entre les entrées et la couche cachée
self.w1 = np.random.randn(input_size, hidden_size) * 0.05

# Poids entre la couche cachée et les sorties
self.w2 = np.random.randn(hidden_size, output_size) * 0.05

# Un biais par neurone caché et par sortie
self.b1 = np.zeros(hidden_size)
self.b2 = np.zeros(output_size)
```

Les poids sont initialisés avec de petites valeurs aléatoires pour obtenir des comportements différents. Les biais commencent à zéro. Ces lignes appartiennent au constructeur de la classe `NeuralNetwork`.

### La fonction d'activation et la propagation

Nous utilisons `tanh`, une fonction non linéaire dont les valeurs sont comprises entre -1 et 1. Attention : dans Humanoid-v5, les actions autorisées sont comprises entre -0,4 et 0,4. La sortie brute du réseau et les limites des actionneurs sont donc deux choses différentes. Dans le laboratoire, on adapte les sorties aux bornes de `env.action_space` avant de les envoyer au simulateur.

```python
def forward(self, observation):
    # Limiter les valeurs extrêmes des observations
    observation = np.tanh(observation)

    # Calculer les activations de la couche cachée
    hidden = np.tanh(observation @ self.w1 + self.b1)

    # Calculer les commandes motrices
    output = np.tanh(hidden @ self.w2 + self.b2)
    return output
```

La première multiplication matricielle transforme les 348 entrées en 16 valeurs. La deuxième transforme ces 16 valeurs en 17 commandes. Le réseau répète ce calcul à chaque étape de simulation.

### Transformer le réseau en génome

Pour que l'algorithme génétique puisse modifier le réseau, nous regroupons ses poids et ses biais dans un tableau à une dimension.

```python
def get_genome(self):
    # Mettre les matrices à plat et réunir les paramètres
    return np.concatenate([
        self.w1.flatten(), self.b1,
        self.w2.flatten(), self.b2
    ])
```

`flatten()` transforme une matrice en vecteur et `concatenate()` assemble les tableaux. Avec notre architecture initiale, le génome contient `348 * 16 + 16 + 16 * 17 + 17 = 5873` valeurs.

La méthode inverse, `set_genome()`, découpe ce tableau et utilise `reshape()` pour reconstruire les matrices. L'ordre des paramètres doit rester identique dans les deux méthodes.

Dans le deuxième atelier, nous allons travailler sur le fichier `neural_network.py`.

## 3. L'entraînement du robot

### La simulation physique

MuJoCo simule la gravité, les articulations, les forces et les collisions. Gymnasium fournit une interface Python pour interagir avec cet environnement. La [documentation officielle de Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) décrit les observations, les actions et les récompenses natives.

<video width="100%" autoplay loop muted playsinline>
    <source src="../images/humanoide.webm" type="video/webm">
</video>

Le robot reçoit des observations, le réseau produit une action, puis la simulation calcule un nouvel état. Ce cycle est répété jusqu'à la fin de l'évaluation.

```python
# Extrait pédagogique : brain contient le réseau à évaluer
observation, info = env.reset(seed=42)

for step in range(200):
    output = brain.forward(observation)
    # Adapter les sorties aux limites des moteurs
    low, high = env.action_space.low, env.action_space.high
    action = low + (output + 1) * (high - low) / 2
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break
```

Cette formule transforme les sorties du réseau, comprises entre -1 et 1, en commandes comprises entre les limites des moteurs. `reset()` initialise l'environnement. `step()` applique une action et retourne notamment les nouvelles observations, la récompense native et les indicateurs de fin. `terminated` signale une fin définie par l'environnement, tandis que `truncated` peut signaler une limite de temps.

### La fonction fitness

La fitness est le score que nous utilisons pour sélectionner les individus. Elle doit représenter le comportement que nous cherchons à obtenir.

Dans les deux premiers exercices, on récompense uniquement le temps de survie. Dans le troisième, on ajoute le déplacement vers l'avant et une pénalité lorsque l'environnement met fin à la simulation.

```python
# Fitness du troisième exercice
fitness = 100 * duration + 50 * distance - 50 * int(terminated)
```

Par exemple, un robot qui avance de 2 mètres et survit 4 secondes sans terminaison obtient 500 points. Les coefficients permettent de donner plus ou moins d'importance à chaque objectif.

Si nous récompensons seulement la distance, le robot pourrait apprendre à se jeter vers l'avant plutôt qu'à marcher. Il faut donc observer le comportement en plus du score. Pour travailler l'équilibre, on peut privilégier la durée de survie, mais celle-ci ne mesure pas directement la stabilité de la posture.

### Répéter les évaluations

Le principe général de l'entraînement est le suivant (pseudocode Python) :

```python
for generation in range(nombre_generations):
    # Évaluer chaque génome dans la simulation
    scores = [evaluate(genome) for genome in population]

    # Produire une nouvelle population
    population = evolution.next_generation(population, scores)
```

`evaluate()` représente ici une fonction qui charge un génome dans le réseau, lance une simulation et retourne un score numérique. Dans le troisième atelier, on va surtout travailler sur la fonction fitness dans `training.py` et observer ses effets.

## 4. Les limites et les améliorations

### La stagnation

Un problème que j'ai souvent rencontré dans DARWIN est la stagnation. Même si l'algorithme continue de créer de nouveaux individus, le meilleur score peut rester identique pendant plusieurs générations.

Dans le deuxième exercice du laboratoire, j'ai testé deux taux de mutation différents, 1 % et 20 %, pendant 100 générations. Dans les deux cas, le meilleur individu a conservé une fitness de 558 et un temps de survie de 5,580 secondes. La moyenne de la population variait, mais aucun individu ne dépassait ce score.

Augmenter le taux de mutation n'est donc pas forcément la solution. On peut aussi essayer de changer l'intensité des mutations, d'augmenter la diversité ou de revoir la fitness. Un optimum local est une explication possible de la stagnation, mais ces résultats ne suffisent pas à le prouver.

![Optimum local](../images/optimum-local.png)

Pour essayer de dépasser certaines de ces limites, j'ai testé plusieurs méthodes dans DARWIN : les mutations adaptatives, les îlots génétiques, les réseaux récurrents, CMA-ES et NEAT. Ces méthodes ne sont pas nécessaires pour réaliser les trois ateliers.

Au fil de mes expériences, j'ai réussi à améliorer le temps de survie du robot et certains de ses déplacements. Pour le moment, il n'arrive pas encore à marcher de manière stable et autonome. C'est aussi ce que je trouve intéressant dans ce projet : un meilleur score ne veut pas forcément dire que le robot a appris le comportement qu'on voulait.

## Sources et ressources

- Fleurent, C. (2019). [Algorithmes génétiques](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/). *Accromath*, 14(2). — Sélection, croisement, mutation et élitisme (français).
- Google for Developers. [Réseaux de neurones](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr). *Machine Learning Crash Course*. — Couches, neurones et fonctions d’activation (français).
- Stanley, K. O. et Miikkulainen, R. (2002). [Evolving Neural Networks through Augmenting Topologies](https://pubmed.ncbi.nlm.nih.gov/12180173/). *Evolutionary Computation*, 10(2), 99–127. DOI : 10.1162/106365602320169811. — Article scientifique sur NEAT (anglais).
- Farama Foundation. [Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/). *Gymnasium Documentation*. — Observations, actions et fonctionnement de la simulation (anglais).

Les exemples Python sont des exemples pédagogiques adaptés du projet DARWIN ; ils ne sont pas extraits de ces publications. Les résultats des expériences proviennent du projet.
