+++
title = "Notes de cours"
weight = 1
+++

# Les algorithmes génétiques et la neuroévolution

## Introduction

L’idée derrière mon projet DARWIN est assez simple. Est-ce qu’un robot peut apprendre à marcher si je ne lui programme pas chaque mouvement ? Pour essayer d’y arriver, je lui donne un réseau neuronal qui contrôle ses articulations. Ensuite, je fais évoluer les paramètres de ce réseau avec un algorithme génétique. C’est ce qu’on appelle la **neuroévolution**.

Dans ces notes, on va voir comment créer une nouvelle génération, comment le réseau neuronal prend ses décisions et comment on peut évaluer les performances du robot.

![Neuroévolution](../images/neuroevolution.png)

*Les schémas de ce cours sont des illustrations pédagogiques générées avec l’aide de l’IA. Ils simplifient les concepts et ne représentent pas des mesures expérimentales.*

Pour un exemple de recherche en neuroévolution, on peut regarder NEAT. Cette méthode fait évoluer les poids ainsi que la structure du réseau. Dans les deux exercices principaux de DARWIN, on commence avec une architecture fixe, donc le nombre de neurones et les connexions restent les mêmes. [Stanley et Miikkulainen (2002)](https://nn.cs.utexas.edu/?stanley:ec02)

## 1. Les algorithmes génétiques

Un algorithme génétique utilise une population de solutions. À chaque génération, on les évalue, on en choisit certaines et on produit de nouvelles variantes. On revient ensuite à l’évaluation pour voir ce que les changements ont donné. [Charles Fleurent, Algorithmes génétiques (Accromath, 2019)](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/)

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

### Du problème à la population

Quand je dis qu’on essaie 100 robots, le simulateur peut en réalité réutiliser le même corps 100 fois. Ce qu’on remplace d’un essai à l’autre, c’est le tableau des paramètres du contrôleur. Deux individus peuvent donc avoir le même corps mais réagir différemment au même déséquilibre. L’un peut plier les jambes, pendant que l’autre tend la jambe ou penche le torse. Le score sert ensuite à comparer ces réactions.

On pourrait utiliser la même idée sans réseau neuronal. Imaginons qu’on veut placer dix cours à l’horaire. Un individu pourrait être un tableau de dix plages horaires. Pour le noter, on pourrait enlever des points à chaque conflit de salle ou d’enseignant, puis comparer les horaires. Une mutation changerait la plage d’un cours. Le principe est le même que dans DARWIN. Il faut décider ce que représente une solution, comment la modifier et comment savoir si elle s’améliore.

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

Dans le premier exercice de DARWIN, on prend les 20 % meilleurs, avec un minimum de deux parents. Avec 30 individus, ça donne six parents possibles. Si je réduis trop le nombre de parents, je risque de repartir toujours des mêmes mouvements. Si je l’augmente, je garde plus de variété dans les solutions que je peux combiner.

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

Le taux de mutation donne à chaque gène une chance d’être modifié. Ici, c’est 2 %. L’intensité règle la taille habituelle du changement. Dans le code, c’est l’écart type du bruit ajouté. `np.sum(mask)` compte le nombre de valeurs sélectionnées. Augmenter le taux fait changer davantage de valeurs en moyenne. Augmenter l’intensité rend chaque changement plus marqué.

On utilise `copy()` pour garder intact le génome du parent. Une mutation peut aider le robot à reprendre son équilibre, le faire tomber plus tôt ou avoir très peu d’effet. Il faut faire un essai pour le savoir. Sur un petit génome, le tirage peut même ne sélectionner aucune valeur.

### L'élitisme

Nous voulons protéger les meilleures solutions déjà trouvées. L'élitisme consiste à copier certains individus sans les modifier.

![Élitisme](../images/elitisme.png)

```python
# Exemple : population contient les génomes et scores leurs fitness
indices = np.argsort(scores)[::-1]
# Conserver les deux meilleurs sans mutation
new_population = [population[i].copy() for i in indices[:2]]
```

Dans cet extrait, `population` contient les génomes et `scores` contient leurs scores dans le même ordre. `copy()` protège les génomes originaux des modifications ultérieures.

### Former une nouvelle génération

Une fois les élites conservées, nous choisissons des parents, créons des descendants par copie ou croisement, puis appliquons la mutation. Nous pouvons aussi ajouter quelques individus aléatoires pour maintenir la diversité.

C'est cette logique que nous allons compléter dans le premier atelier, dans `evolution.py`.

Dans l’atelier, la population de 30 se compose de 2 élites, 25 descendants et 3 nouveaux génomes aléatoires. Imaginez qu’on a trouvé un robot capable de tenir debout. Les deux élites permettent de garder le comportement des meilleurs individus pendant qu’on en teste d’autres. Les descendants servent à explorer des variantes, par exemple modifier un peu la réaction du robot quand il bascule. Les trois individus aléatoires permettent d’essayer des paramètres qui ne viennent pas de cette famille. Ces proportions sont des réglages du laboratoire. Elles peuvent être modifiées si la population manque de variété.

## 2. Les réseaux neuronaux

Un réseau neuronal transforme des entrées en sorties par une suite de calculs organisés en couches. Dans DARWIN, l’algorithme génétique cherche les valeurs des poids et des biais en comparant des essais complets. [Cours de Google sur les réseaux de neurones](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr)

L'algorithme génétique fait évoluer les individus, mais il ne décide pas directement comment le robot doit bouger. C'est le rôle du réseau neuronal.

![Réseau neuronal](../images/reseau-neuronal.png)

### Les entrées, les couches et les sorties

Dans l'architecture initiale de DARWIN, le réseau reçoit 348 valeurs d'observation, possède 16 neurones cachés et produit 17 commandes motrices. Les observations décrivent notamment la position, les vitesses et d'autres informations physiques du robot.

Imaginez que le robot commence à pencher. Les observations changent et le réseau refait son calcul à partir de ces nouvelles valeurs. Par exemple, deux robots qui lisent le même état physique peuvent produire des commandes différentes si leurs poids diffèrent. C’est pour ça que deux génomes évalués dans les mêmes conditions peuvent donner deux comportements différents. La couche de 16 neurones se trouve entre les entrées et les sorties. Ses valeurs intermédiaires servent au calcul, puis le dernier calcul donne les commandes envoyées au corps.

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

On utilise `tanh`, une fonction qui ramène les valeurs entre −1 et 1. Une petite valeur reste proche de zéro, tandis qu’une valeur très grande se rapproche de 1 ou de −1. Placée entre les couches, cette fonction permet au réseau de produire des réponses plus variées qu’une simple combinaison linéaire de ses entrées. Dans Humanoid-v5, les commandes vont de −0,4 à 0,4 par défaut. Le script d’entraînement convertit donc la sortie du réseau vers les bornes de `env.action_space` avant de l’envoyer au simulateur.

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

L’ordre des blocs sert aussi quand on recharge un génome sauvegardé. Imaginons que je lis d’abord les biais alors que le fichier commence par les poids. Même si le tableau contient bien 5 873 valeurs, je ne reconstruis plus le réseau qui a été évalué. Le robot peut donc bouger autrement avec le même fichier. Dans le deuxième exercice, on peut vérifier cette opération en comparant les sorties du réseau avant et après le chargement pour une observation identique. Si la définition du réseau change, par exemple si on ajoute des neurones, il faut également vérifier que l’ancien génome correspond encore à la nouvelle forme.

## 3. L'entraînement du robot

### La simulation physique

MuJoCo calcule la physique, entre autres la gravité, le mouvement des articulations et les contacts avec le sol. Gymnasium donne au script Python une manière de réinitialiser l’environnement, d’envoyer des actions et de recevoir des observations. [Documentation de MuJoCo](https://mujoco.readthedocs.io/en/stable/overview.html) · [Documentation de Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/)

[Voir la vidéo de DARWIN en simulation](https://raw.githubusercontent.com/Eds8n/420-5G4-projet-A26/8d6d76c1058ca0f32655bfc10068e0e144adddca/content/Projet/remises/darwin/images/humanoide.webm)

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

### Ce qui se passe pendant un essai

Voyez un essai comme une série de petits allers-retours entre le cerveau et le corps. On lit d’abord l’observation, on calcule les commandes, puis on les envoie au simulateur. La physique avance d’une étape et nous renvoie le nouvel état. Si le pied vient de toucher le sol, par exemple, le corps peut réagir autrement à l’étape suivante. Le réseau refait son calcul avec la nouvelle observation. Les poids du réseau restent les mêmes pendant tout cet essai.

Une fois l’essai fini, on mesure ce qui s’est passé. Le nombre d’étapes multiplié par `env.unwrapped.dt` donne le temps simulé. La position sur X à la fin moins celle du début donne le déplacement signé. Si le robot finit 10 cm derrière son point de départ, on note −0,10 m. On peut exclure la récompense native de Gymnasium et construire notre propre score à partir de ces mesures. Dans le laboratoire, c’est justement ce que fait `calculate_fitness()`. Les indicateurs de fin servent à arrêter l’essai et à savoir si la pénalité de terminaison s’applique. Une troncature par limite de temps ne déclenche pas cette pénalité à elle seule. [API de Gymnasium](https://gymnasium.farama.org/api/env/)

### La fonction fitness

La fitness est le score que nous utilisons pour sélectionner les individus. Elle doit représenter le comportement que nous cherchons à obtenir.

Dans les deux premiers exercices, on récompense la durée de survie. Dans le chapitre bonus, on ajoute des points pour le déplacement vers l’avant et on retranche 50 points lorsque `terminated` est vrai.

```python
# Fitness du troisième exercice
fitness = 100 * duration + 50 * distance - 50 * int(terminated)
```

Par exemple, un robot qui avance de 2 mètres et survit 4 secondes sans terminaison obtient 500 points. Les coefficients permettent de donner plus ou moins d'importance à chaque objectif.

Si nous récompensons seulement la distance, le robot pourrait apprendre à se jeter vers l'avant plutôt qu'à marcher. Il faut donc observer le comportement en plus du score. Pour travailler l'équilibre, on peut privilégier la durée de survie, mais celle-ci ne mesure pas directement la stabilité de la posture.

Imaginons deux robots qui tiennent trois secondes. Le premier avance d’un mètre puis tombe. Le second avance d’un demi-mètre et atteint la limite d’étapes. Avec le coefficient de distance de 50, le premier reçoit 300 points et le second 325. Si je passe ce coefficient à 150, le premier reçoit 400 points et le second 375. En changeant la formule, j’ai inversé leur classement alors que leurs mouvements sont restés les mêmes. C’est concret dans un entraînement puisque le parent sélectionné peut changer parce que le score donne maintenant plus d’importance à l’avancée.

### Répéter les évaluations

Le principe général de l'entraînement est le suivant (pseudocode Python) :

```python
for generation in range(nombre_generations):
    # Évaluer chaque génome dans la simulation
    scores = [evaluate(genome) for genome in population]

    # Produire une nouvelle population
    population = evolution.next_generation(population, scores)
```

Dans ce pseudocode, on garde seulement le score de chaque essai. Dans `training.py`, `evaluate()` retourne aussi la durée et la distance. Dans le chapitre bonus, vous pouvez suivre cette boucle et tester ce qui change quand vous donnez plus d’importance au déplacement.

### Comparer deux entraînements

Si je veux savoir ce que change un coefficient, je commence par lancer deux essais avec le même génome de départ, la même taille de population et la même graine. Je change seulement le coefficient que je veux étudier. Garder la même graine aide à reproduire les tirages dans les mêmes conditions. Quand j’ai trouvé un résultat intéressant, je peux ensuite changer les états initiaux pour voir si le robot se comporte encore de la même façon quand il part avec un peu plus de déséquilibre.

Le fichier `scores.csv` permet de faire une première comparaison. Je regarde la meilleure fitness pour savoir si la sélection a trouvé un score plus haut, et la moyenne pour voir comment le groupe évolue. Si la formule du score change entre deux entraînements, je compare aussi des mesures qui gardent les mêmes unités, comme la durée et le déplacement. J’utilise le replay pour regarder les pieds et le torse. Si le robot avance parce qu’il tombe vers l’avant, j’ai bien un déplacement dans le tableau. Pour parler de marche, je veux plutôt voir le pied reprendre le poids du corps après s’être posé et le robot enchaîner le mouvement.

## 4. Les limites et les améliorations

### La stagnation

Un problème que j'ai souvent rencontré dans DARWIN est la stagnation. Même si l'algorithme continue de créer de nouveaux individus, le meilleur score peut rester identique pendant plusieurs générations.

Dans le deuxième exercice du laboratoire, j'ai testé deux taux de mutation différents, 1 % et 20 %, pendant 100 générations. Dans les deux cas, le meilleur individu a conservé une fitness de 558 et un temps de survie de 5,580 secondes. La moyenne de la population variait, mais aucun individu ne dépassait ce score.

Augmenter le taux de mutation n'est donc pas forcément la solution. On peut aussi essayer de changer l'intensité des mutations, d'augmenter la diversité ou de revoir la fitness. Un optimum local est une explication possible de la stagnation, mais ces résultats ne suffisent pas à le prouver.

![Optimum local](../images/optimum-local.png)

Pour essayer de dépasser certaines de ces limites, j’ai exploré d’autres approches dans DARWIN, dont les mutations adaptatives, les îlots génétiques, les réseaux récurrents, CMA-ES et NEAT. Par exemple, avec des îlots, l’idée est de faire évoluer plusieurs petites populations qui s’échangent parfois des individus. Chaque groupe peut explorer une direction différente. Avec NEAT, on peut étudier l’effet de nouvelles connexions. Avec CMA-ES, on cherche plutôt à mieux orienter les variations dans un espace de paramètres continus en adaptant la façon dont elles sont tirées. [Stanley et Miikkulainen (2002)](https://nn.cs.utexas.edu/?stanley:ec02) · [Tutoriel de Nikolaus Hansen sur CMA-ES](https://arxiv.org/abs/1604.00772)

Au fil de mes expériences, j’ai amélioré le temps de survie du robot et certains de ses déplacements. J’ai aussi observé quelques pas en simulation. La marche stable et autonome reste à démontrer. C’est ce que je retiens du projet. Si le score monte, je peux vérifier quelle mesure l’a fait monter, puis regarder le replay pour voir ce que le robot a réellement appris.

## Sources et ressources

- Fleurent, C. (2019). [Algorithmes génétiques](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/). *Accromath*, 14(2). — Sélection, croisement, mutation et élitisme (français).
- Google for Developers. [Réseaux de neurones](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr). *Machine Learning Crash Course*. — Couches, neurones et fonctions d’activation (français).
- Stanley, K. O. et Miikkulainen, R. (2002). [Evolving Neural Networks through Augmenting Topologies](https://nn.cs.utexas.edu/?stanley:ec02). *Evolutionary Computation*, 10(2), 99–127. DOI : 10.1162/106365602320169811. — Article scientifique sur NEAT (anglais).
- Farama Foundation. [Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/). *Gymnasium Documentation*. — Observations, actions et fonctionnement de la simulation (anglais).

- Farama Foundation. [API Env](https://gymnasium.farama.org/api/env/). — Retour de `reset()` et de `step()`, indicateurs de fin et de troncature.
- MuJoCo. [Overview](https://mujoco.readthedocs.io/en/stable/overview.html). — Simulation des corps articulés et des contacts.
- Hansen, N. [The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772). — Recherche et adaptation d’une distribution de paramètres continus.
- NumPy. [Référence de `numpy.tanh`](https://numpy.org/doc/stable/reference/generated/numpy.tanh.html). — Fonction d’activation utilisée dans les exemples.

Les exemples Python sont des adaptations pédagogiques de DARWIN. Les résultats d’expériences proviennent du projet.
