+++
title = "Notes de cours"
weight = 1
+++

# Les algorithmes génétiques et la neuroévolution

## Introduction

Comment apprendre à un robot à marcher sans lui
programmer directement chacun de ses mouvements ?

Dans le projet DARWIN, nous explorons une méthode
inspirée de l'évolution naturelle.

Au lieu de programmer une solution précise, nous
créons plusieurs solutions et nous conservons
progressivement les meilleures.

Pour réaliser cela, nous utilisons deux concepts :

- Les algorithmes génétiques.
- Les réseaux neuronaux artificiels.

La combinaison de ces deux concepts s'appelle
la neuroévolution.

---

## 1. Les algorithmes génétiques

Un algorithme génétique est une méthode permettant
de rechercher une bonne solution à un problème
en s'inspirant de l'évolution naturelle.

Imaginons une population de 100 robots qui essaient
tous de rester debout.

Certains tombent immédiatement, tandis que d'autres
restent debout plus longtemps.

L'algorithme favorise les meilleurs robots pour
produire une nouvelle génération.

Ce processus est répété plusieurs fois.

![Cycle génétique](../images/algorithme-genetique.png)

### 1.1 Le vocabulaire de base

| Terme | Définition |
|---|---|
| Individu | Une solution possible au problème. |
| Population | Ensemble des individus. |
| Génome | Informations définissant un individu. |
| Gène | Un élément du génome. |
| Fitness | Score de performance d'un individu. |
| Génération | Un cycle d'évolution de la population. |

Dans DARWIN, chaque individu possède son propre
réseau neuronal pour contrôler le robot.

### 1.2 Le fonctionnement

1. Créer une population initiale.
2. Évaluer chaque individu.
3. Sélectionner les parents.
4. Produire des descendants.
5. Former une nouvelle génération.
6. Recommencer.

L'objectif est d'améliorer progressivement
les solutions.

---

## 2. Les mécanismes de reproduction

### 2.1 La sélection

La sélection consiste à choisir les individus
qui pourront participer à la reproduction.

Les individus ayant une meilleure fitness
sont généralement favorisés.

### 2.2 Le croisement

Le croisement consiste à combiner les gènes
de deux parents pour créer un descendant.

Par exemple :

- Parent A : [1, 2, 3, 4]
- Parent B : [5, 6, 7, 8]
- Enfant : [1, 6, 3, 8]

L'enfant possède des caractéristiques provenant
des deux parents.

![Croisement](../images/croisement.png)

### 2.3 La mutation

La mutation consiste à modifier aléatoirement
une partie du génome.

Par exemple :

- Avant : [1, 2, 3, 4]
- Après : [1, 2, 3.5, 4]

Une mutation peut améliorer ou détériorer
la performance d'un individu.

Elle permet de découvrir de nouvelles solutions.

![Mutation](../images/mutation.png)

### 2.4 L'élitisme

L'élitisme consiste à conserver certains des
meilleurs individus sans les modifier.

Par exemple, dans une population de 100 individus,
les 5 meilleurs peuvent être transférés directement
dans la génération suivante.

Cela permet de protéger les meilleures solutions
déjà découvertes.

![Élitisme](../images/elitisme.png)

---

## 3. La fonction fitness

La fitness est une fonction qui attribue un score
à chaque individu selon sa performance.

Elle permet à l'algorithme de déterminer quelles
solutions sont les plus intéressantes.

### 3.1 Exemple simple

Imaginons que notre objectif soit de faire avancer
un robot tout en évitant les chutes.

Nous pourrions utiliser la formule suivante :

Fitness = distance × 100 + durée × 50 - pénalité

Un robot qui avance de 2 mètres et reste debout
pendant 4 secondes, sans pénalité, obtient :

Fitness = 2 × 100 + 4 × 50 = 400

Cette formule est un exemple pédagogique.

### 3.2 Les récompenses et les pénalités

Dans DARWIN, plusieurs critères ont été utilisés :

- La distance parcourue.
- La durée avant la chute.
- La stabilité du corps.
- L'alternance des pieds.
- Le glissement des pieds.
- Les commandes motrices utilisées.

Certains critères augmentent le score, tandis
que d'autres le diminuent.

### 3.3 Les limites de la fitness

Une fitness élevée ne signifie pas nécessairement
que le robot a appris le comportement souhaité.

Par exemple, si nous récompensons uniquement
la distance, le robot pourrait obtenir un bon
score en glissant ou en tombant vers l'avant.

Il est donc important d'observer son comportement
en plus de son score.

---

## 4. Les réseaux neuronaux

Un réseau neuronal artificiel est un modèle
mathématique capable de transformer des
informations en décisions.

Dans DARWIN, il représente le cerveau du robot.

![Réseau neuronal](../images/reseau-neuronal.png)

### 4.1 La structure

Un réseau neuronal peut contenir trois types
de couches :

- La couche d'entrée : reçoit les informations.
- Les couches cachées : effectuent les calculs.
- La couche de sortie : produit les décisions.

### 4.2 Les poids et les biais

Un poids détermine comment une information
influence le calcul d'un neurone.

Un biais est une valeur supplémentaire qui
permet d'ajuster ce calcul.

Par exemple :

Résultat = entrée × poids + biais

En modifiant les poids et les biais, on peut
modifier le comportement du réseau neuronal.

### 4.3 La fonction d'activation

Une fonction d'activation transforme le résultat
du calcul effectué par un neurone.

Elle permet notamment au réseau de représenter
des comportements plus complexes.

Dans nos premiers réseaux neuronaux, nous
utilisons la fonction tanh.

Cette fonction produit des valeurs comprises
entre -1 et 1.

### 4.4 Les entrées et les sorties de DARWIN

Dans notre architecture initiale sous MuJoCo,
le réseau reçoit 348 valeurs d'observation.

Ces informations représentent notamment :

- La position du corps.
- La vitesse des articulations.
- L'orientation du corps.
- Différentes informations physiques.

Le réseau produit ensuite 17 commandes motrices.

Ces commandes permettent d'agir sur le corps
de l'humanoïde.

---

## 5. La neuroévolution

La neuroévolution consiste à utiliser des
méthodes évolutionnaires pour faire évoluer
des réseaux neuronaux.

Dans nos premières expériences, les poids
et les biais du réseau forment le génome.

L'algorithme génétique modifie ce génome
pour découvrir de meilleurs comportements.

![Neuroévolution](../images/neuroevolution.png)

### La différence entre les deux systèmes

Le réseau neuronal décide comment le robot agit.

L'algorithme génétique décide quels réseaux
sont sélectionnés et comment ils évoluent.

Le robot ne reçoit pas une liste de mouvements
à reproduire.

Il découvre des comportements à travers
les évaluations et les générations.

---

## 6. La simulation physique

Pour réaliser DARWIN, nous utilisons deux outils :

- MuJoCo.
- Gymnasium.

MuJoCo est un moteur physique qui simule
notamment la gravité, les articulations,
les forces et les collisions.

Gymnasium fournit une interface permettant
d'utiliser des environnements de simulation
en Python.

<video width="100%" autoplay loop muted playsinline>
    <source src="../images/humanoide.webm" type="video/webm">
</video>

### Le cycle de simulation

1. Le robot reçoit les informations sur son corps.
2. Le réseau neuronal calcule une action.
3. MuJoCo applique cette action.
4. L'environnement retourne un nouvel état.
5. Le processus recommence.

Ce cycle permet d'évaluer chaque individu
sans utiliser un véritable robot physique.

---

## 7. Les difficultés de l'évolution

### 7.1 La stagnation

La stagnation apparaît lorsque l'algorithme
n'arrive plus à améliorer ses résultats pendant
plusieurs générations.

Par exemple, plusieurs expériences de DARWIN
sont restées bloquées autour d'une fitness
de 993,40.

### 7.2 L'optimum local

Imaginons une montagne avec plusieurs sommets.

Un individu peut atteindre un sommet sans
savoir qu'il existe un sommet plus élevé
ailleurs.

Ce premier sommet représente un optimum local.

![Optimum local](../images/optimum-local.png)

En informatique, cela signifie qu'une solution
peut être meilleure que les solutions voisines
sans être la meilleure solution possible.

Un optimum local est une explication possible
de la stagnation, mais pas la seule.

### 7.3 La diversité génétique

La diversité génétique représente les différences
entre les génomes d'une population.

Si tous les individus deviennent trop similaires,
l'algorithme risque d'explorer moins de solutions.

Maintenir une population diversifiée peut aider
à découvrir de nouveaux comportements.

---

## 8. Les méthodes d'amélioration

### 8.1 Les mutations adaptatives

Dans un algorithme génétique classique, le taux
de mutation peut rester identique pendant
tout l'entraînement.

Une mutation adaptative permet de modifier
ce taux selon la progression de l'algorithme.

Dans DARWIN 009, nous avons testé trois niveaux :

- 2 % de mutation au départ.
- 5 % après 30 générations de stagnation.
- 10 % après 60 générations de stagnation.

L'objectif était d'explorer davantage de
solutions lorsque l'évolution était bloquée.

Cette méthode n'a pas permis de dépasser
le meilleur score de cette expérience.

### 8.2 La mémoire neuronale

Un réseau neuronal classique utilise les
informations qu'il reçoit actuellement.

Un réseau neuronal récurrent peut également
utiliser un état interne provenant des
calculs précédents.

![Mémoire neuronale](../images/memoire-neuronale.png)

Dans DARWIN 011, nous avons ajouté 256
connexions récurrentes au réseau.

L'objectif était de permettre au robot de
tenir compte de ses états précédents.

Cependant, les connexions récurrentes du
meilleur individu sont restées à zéro.

La capacité de mémorisation n'a donc pas
été exploitée par ce champion.

### 8.3 Les îlots génétiques

Le modèle en îlots consiste à diviser une
population en plusieurs groupes indépendants.

On peut comparer ces groupes à des villages
qui évoluent séparément.

![Îlots génétiques](../images/ilots-genetiques.png)

Dans DARWIN 012, nous avons créé :

| Îlot | Population | Taux de mutation |
|---|---:|---:|
| A | 50 | 1 % |
| B | 50 | 2 % |
| C | 50 | 5 % |
| D | 50 | 10 % |

Toutes les 20 générations, chaque îlot
transmet son champion à un autre îlot.

Ce processus s'appelle la migration.

L'objectif est de préserver la diversité
et d'explorer plusieurs solutions.

Cette expérience a maintenu une diversité
génétique, mais n'a pas amélioré le record.

### 8.4 CMA-ES

CMA-ES signifie :

Covariance Matrix Adaptation Evolution Strategy.

Il s'agit d'une méthode d'optimisation
évolutionnaire utilisant des probabilités.

Imaginons que nous cherchions un trésor
sans connaître son emplacement.

Nous explorons plusieurs endroits, puis
nous adaptons notre zone de recherche
selon les meilleurs résultats.

![CMA-ES](../images/cma-es.png)

CMA-ES fonctionne selon une idée similaire.

1. Générer plusieurs solutions candidates.
2. Évaluer leur performance.
3. Adapter la distribution de recherche.
4. Générer de nouvelles solutions.

Contrairement à notre algorithme génétique
classique, CMA-ES ne repose pas sur le
croisement traditionnel de deux parents.

Dans DARWIN 013, nous avons utilisé une
version diagonale de CMA-ES pour réduire
le coût des calculs.

Cette version adapte notamment l'amplitude
de recherche et la variation de chaque
paramètre.

Elle n'a cependant pas permis de dépasser
notre ancien record.

### 8.5 NEAT

NEAT signifie :

NeuroEvolution of Augmenting Topologies.

Dans nos premières expériences, la structure
du réseau neuronal était définie à l'avance.

L'algorithme modifiait principalement les
poids et les biais.

NEAT permet également de faire évoluer
la structure du réseau neuronal.

![NEAT](../images/neat.png)

Il peut notamment :

- Ajouter des neurones.
- Ajouter des connexions.
- Modifier les poids.
- Désactiver des connexions.

Selon l'implémentation, des éléments du
réseau peuvent également être supprimés.

L'objectif est de permettre à l'évolution
de découvrir une architecture adaptée
au problème.

### La spéciation

NEAT utilise également un mécanisme appelé
spéciation.

Il consiste à regrouper les individus
possédant des génomes similaires.

Cela permet de protéger certaines nouvelles
architectures pendant leur développement.

Contrairement aux îlots génétiques, les
espèces sont formées selon la similarité
des génomes.

Dans DARWIN 014, nous sommes repartis
avec une nouvelle population et des réseaux
sans neurone caché.

Après 100 générations, notre meilleur
individu possédait 12 neurones cachés
et 242 connexions actives.

Son meilleur score était de 881,99.

La poursuite de l'expérience n'a pas
permis de dépasser ce record.

---

## 9. L'évolution du projet DARWIN

Chaque expérience représente une tentative
de résoudre un problème rencontré pendant
le développement.

| Expérience | Objectif principal |
|---|---|
| 001 à 002 | Découvrir la simulation et la neuroévolution. |
| 003 à 005 | Améliorer la fonction fitness. |
| 006 | Récompenser les pas et pénaliser le glissement. |
| 007 | Améliorer les mutations et les croisements. |
| 008 | Accélérer les évaluations avec plusieurs processus. |
| 009 | Adapter les mutations et améliorer la détection des pas. |
| 010 | Apprendre l'équilibre avant la marche. |
| 011 | Introduire une mémoire neuronale. |
| 012 | Diviser la population en îlots. |
| 013 | Tester CMA-ES. |
| 014 | Faire évoluer la structure neuronale avec NEAT. |

### Les résultats

Certaines expériences ont permis d'améliorer
la durée de survie et les déplacements
de l'humanoïde.

La parallélisation a également permis
d'accélérer les évaluations.

Cependant, plusieurs méthodes d'optimisation
n'ont pas réussi à sortir de la stagnation.

Une marche stable et autonome reste
à démontrer.

![Progression de DARWIN](../images/progression-darwin.png)

---

## 10. Conclusion

Les algorithmes génétiques permettent de
rechercher des solutions sans programmer
directement leur comportement.

La neuroévolution applique cette idée
aux réseaux neuronaux.

Le projet DARWIN permet d'explorer
plusieurs concepts importants :

- L'évolution artificielle.
- L'optimisation.
- Les réseaux neuronaux.
- La diversité génétique.
- La simulation physique.
- L'apprentissage de comportements complexes.

Les expériences montrent également que
l'amélioration d'un score ne garantit pas
l'obtention du comportement recherché.

Il est donc nécessaire de tester, observer,
analyser et améliorer progressivement
les méthodes utilisées.

---

## Sources

- [Gymnasium](https://gymnasium.farama.org/)
- [MuJoCo](https://mujoco.org/)
- [NEAT-Python](https://neat-python.readthedocs.io/)
- [CMA-ES](https://cma-es.github.io/)
- [MarI/O - Machine Learning for Video Games](https://youtu.be/9Zk_hY_CjiE)
- [Neuroevolution Explained by Example](https://youtu.be/SvSITj67lx8)