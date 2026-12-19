+++
title = "Veille technologique"
weight = 2
+++

## Introduction

Avant de commencer DARWIN, je voulais mieux comprendre comment les algorithmes génétiques et les réseaux neuronaux peuvent être utilisés pour faire apprendre à un robot à marcher. Mon objectif était de trouver des explications accessibles, des sources fiables et des technologies que je pouvais utiliser dans mon projet.

## 1. Première recherche avec un LLM

### Requête initiale

Voici une reformulation du type de question posée au début du projet. La requête originale exacte n'a pas été conservée dans cette veille :

> Je veux comprendre comment les algorithmes génétiques et la neuroévolution peuvent être utilisés pour apprendre à un humanoïde virtuel à marcher. Quels sont les concepts importants, les technologies à connaître et les principales difficultés ?

### Outil utilisé

- **Outil** — ChatGPT (OpenAI).
- **Modèle et mode de la première recherche** Chat GPT-6.2 medium
- **Utilisation** — J’ai utilisé ChatGPT pour trouver des mots-clés et des ressources sur la neuroévolution, puis pour comprendre comment relier un réseau neuronal à un simulateur. J’ai utilisé la recherche web pour vérifier les sources dans un deuxième temps.

### Résultat obtenu

Cette première recherche m'a aidé à identifier les concepts importants : les algorithmes génétiques, les réseaux neuronaux, la fitness, la diversité génétique, la stagnation et la simulation physique. Cela m'a donné une direction pour approfondir le sujet. Il s'agit d'un résumé rétrospectif, et non de la réponse originale intégrale.

### Discussion critique

La réponse était utile pour découvrir les concepts et organiser mes recherches. Cependant, une explication générale de la neuroévolution ne suffit pas pour réaliser une simulation fonctionnelle. Il faut aussi comprendre comment récupérer les observations, contrôler les articulations et évaluer le comportement du robot.

Un autre problème est que l'amélioration de la fitness ne signifie pas nécessairement que le robot apprend à marcher. Dans DARWIN, certaines solutions permettent surtout de retarder la chute. Il faut donc observer les simulations et ne pas se fier uniquement aux scores.

Le plan de recherche retenu couvre trois aspects : le fonctionnement des algorithmes génétiques, les réseaux neuronaux et leur utilisation dans une simulation physique. Les méthodes plus avancées, comme NEAT, permettent ensuite d'approfondir le sujet.

### Requête de validation avec recherche web

Vers la fin du projet, j’ai utilisé ChatGPT avec la recherche web pour vérifier les sources de mes notes et trouver un projet comparable à DARWIN. J’ai consulté le code de BipedalWalker pour voir comment un autre développeur répartit le travail entre le réseau neuronal, l’algorithme génétique et la simulation. Cette comparaison a eu lieu après l’implémentation de DARWIN.

> Pour DARWIN, cartographie la neuroévolution d’un humanoïde simulé avec Humanoid-v5. Quelles sources primaires permettent de vérifier la boucle observation-action, l’évolution des poids d’un réseau à architecture fixe et le rôle de la fitness ? Compare le projet BipedalWalker de Josep Audenis et l’étude Deep Neuroevolution de Such et al., en précisant les différences avec DARWIN.

**Synthèse obtenue.** Gymnasium documente ce qu’on reçoit du simulateur et les commandes qu’on peut lui envoyer. Dans DARWIN, le réseau produit ces commandes et chaque génome représente ses paramètres. La simulation permet de mesurer le comportement, puis la fitness sert à comparer les génomes. Le projet de Josep Audenis montre une démarche comparable avec un robot bipède et du code Python séparé par rôle. Such et ses collègues testent l’évolution des poids sur un humanoïde dans MuJoCo. Leur algorithme utilise la sélection, la mutation et l’élitisme. Dans le laboratoire DARWIN, j’utilise aussi le croisement et une fitness fondée sur des mesures que je peux comparer en replay. [Gymnasium](https://gymnasium.farama.org/environments/mujoco/humanoid/) · [Projet de Josep Audenis](https://github.com/josep-audenis/neuroevolution-bipedal-walker) · [Such et coll., § 3.1 et § 4.3](https://arxiv.org/abs/1712.06567)

## 2. Audit des citations et vérification

Une réponse d'un LLM ne suffit pas comme source technique. Les références suivantes ont fait l'objet d'une vérification complémentaire avec l'aide de ChatGPT (GPT-6.2, recherche web), le 15 décembre 2026. La réponse initiale et ses citations exactes n'ayant pas été retrouvées, cet audit compare les notions retenues dans DARWIN aux sources originales plutôt que de prétendre vérifier mot pour mot la première réponse.

| Ressource | Résultat de la vérification |
|---|---|
| [Charles Fleurent — Algorithmes génétiques, Accromath (2019)](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/) | L'article confirme les principes de sélection, de croisement, de mutation et d'évaluation. Il présente notamment une sélection proportionnelle au score, alors que DARWIN sélectionne les 20 % meilleurs individus comme parents. Il existe donc plusieurs façons d'implémenter la sélection. |
| [Google — Réseaux de neurones](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr) | Le cours présente les neurones, les couches cachées et les fonctions d'activation. Il aborde également la rétropropagation, qui n'est pas utilisée dans le laboratoire DARWIN : les paramètres y évoluent avec un algorithme génétique. |
| [Stanley et Miikkulainen — Evolving Neural Networks through Augmenting Topologies (2002)](https://nn.cs.utexas.edu/?stanley:ec02) | L'article original confirme que NEAT fait évoluer les poids et la structure des réseaux neuronaux. Ses résultats expérimentaux ne garantissent toutefois pas que NEAT permettra à DARWIN de sortir de la stagnation. |
| [Gymnasium — Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) | La documentation confirme que l'environnement par défaut fournit 348 observations et accepte 17 commandes comprises entre -0,4 et 0,4. Les sorties de tanh doivent donc être adaptées aux limites de l'environnement. |
| [Gymnasium — API de l’environnement](https://gymnasium.farama.org/api/env/) | L’API confirme que `step()` renvoie une nouvelle observation, une récompense et deux indicateurs de fin. Dans le bonus, je calcule ma propre fitness à partir de la durée, du déplacement et de `terminated`. |
| [Josep Audenis — Neuroevolution BipedalWalker-v3](https://github.com/josep-audenis/neuroevolution-bipedal-walker) | Le dépôt confirme le découpage entre réseau, algorithme génétique et essai dans le simulateur. Son code sélectionne par tournoi et évalue un robot dans BipedalWalker-v3. Le laboratoire DARWIN sélectionne d’abord les individus les mieux classés et utilise Humanoid-v5. |
| [Such et coll. — Deep Neuroevolution](https://arxiv.org/abs/1712.06567) | La section 3.1 confirme la sélection des meilleurs, la mutation gaussienne et l’élitisme. Les auteurs indiquent qu’ils ont écarté le croisement de cette expérience. L’article inclut un humanoïde dans MuJoCo et permet de comparer les méthodes sans extrapoler les résultats à DARWIN. |

Ces vérifications aident à séparer ce qui vient des références de ce que j’ai choisi pour DARWIN.

## 3. Comparaison avec une recherche manuelle

Le LLM est pratique pour obtenir rapidement une vue d'ensemble du sujet et identifier des mots-clés. Une recherche directe dans la documentation officielle est cependant plus adaptée lorsqu'il faut connaître les paramètres exacts d'une technologie.

Par exemple, dans DARWIN, le réseau reçoit 348 observations et produit 17 commandes. La documentation de Gymnasium permet de vérifier ces dimensions ainsi que les limites des actions. Ces informations sont nécessaires pour programmer correctement le réseau neuronal et communiquer avec le simulateur.

Un moteur de recherche classique permet de trouver des articles et des documentations, tandis que le LLM facilite leur synthèse. Les dépôts GitHub permettent aussi de consulter le code, les changements de version et les problèmes rencontrés par d'autres développeurs.

Les ressources retenues sont complémentaires : aucune ne couvre à elle seule tous les aspects de DARWIN. Accromath explique les algorithmes génétiques, Google présente les réseaux neuronaux et Gymnasium documente la simulation. L'article sur NEAT approfondit la neuroévolution.

### Comparaison du code avec BipedalWalker

J’ai consulté le projet de Josep Audenis **après l’implémentation de DARWIN**, pour voir comment une autre personne organise un projet semblable. Voici ce que j’ai retrouvé dans les deux projets.

| Rôle dans DARWIN | Code équivalent dans BipedalWalker |
|---|---|
| `neural_network.py` construit le réseau à partir de ses paramètres et calcule les commandes. | [neural_network.py](https://github.com/josep-audenis/neuroevolution-bipedal-walker/blob/main/src/evolution/neural_network.py) |
| `evolution.py` sélectionne les parents, combine les génomes et applique les mutations. | [genetic_algorithm.py](https://github.com/josep-audenis/neuroevolution-bipedal-walker/blob/main/src/evolution/genetic_algorithm.py) |
| `evaluate()` dans `training.py` fait passer un génome dans la simulation et mesure son comportement. | [bipedalwalker_runner.py](https://github.com/josep-audenis/neuroevolution-bipedal-walker/blob/main/src/environment/bipedalwalker_runner.py) |
| `main()` dans `training.py` coordonne les générations et enregistre les résultats. | [main.py](https://github.com/josep-audenis/neuroevolution-bipedal-walker/blob/main/src/main.py) |

### Utilisation de ChatGPT dans DARWIN

J’ai utilisé ChatGPT pour apprendre les concepts, préparer les explications et obtenir des propositions de code. J’ai repris des extraits pour le réseau et l’algorithme génétique, et j’ai utilisé un script d’entraînement généré avec son aide. Ensuite, j’ai exécuté des essais, comparé les résultats et regardé les replays pour comprendre les effets de la fitness et de la mutation. C’est en faisant ces essais que j’ai vu qu’un robot peut améliorer son score en tenant debout plus longtemps et qu’il faut observer ses mouvements pour savoir s’il marche.

## 4. Source pivot

La source pivot pour la neuroévolution à architecture fixe est l’article de Such et ses collègues. La section 3.1 décrit le cycle que j’explique dans le cours : évaluer les réseaux, sélectionner des parents, muter leurs paramètres et conserver une élite. La section 4.3 montre l’application à la locomotion humanoïde. L’article de Stanley et Miikkulainen complète cette référence en montrant comment NEAT peut faire évoluer la structure du réseau. [Deep Neuroevolution](https://arxiv.org/abs/1712.06567) · [Article original sur NEAT](https://nn.cs.utexas.edu/?stanley:ec02)

Pour la partie pratique, la source principale est la [documentation de Gymnasium sur Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/). Elle est directement liée à l'environnement utilisé dans DARWIN et fournit les informations nécessaires pour comprendre les observations et les actions du robot.

MuJoCo est le moteur physique qui simule notamment les articulations, la gravité et les collisions. Sa [documentation officielle](https://mujoco.readthedocs.io/en/stable/) constitue une ressource complémentaire.

## 5. Corpus retenu pour les notes de cours

| Source | Raison du choix |
|---|---|
| [Accromath](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/) | Article pédagogique en français, signé par un auteur identifié, pour expliquer les bases des algorithmes génétiques. |
| [Google for Developers](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr) | Cours technique accessible en français pour expliquer les réseaux neuronaux. |
| [Stanley et Miikkulainen (2002)](https://nn.cs.utexas.edu/?stanley:ec02) | Publication scientifique originale pour approfondir la neuroévolution et NEAT. |
| [Gymnasium](https://gymnasium.farama.org/environments/mujoco/humanoid/) | Documentation officielle de l'environnement utilisé dans le laboratoire. |
| [MuJoCo](https://mujoco.readthedocs.io/en/stable/) | Documentation officielle du moteur physique. |
| [NumPy — Référence de tanh](https://numpy.org/doc/stable/reference/generated/numpy.tanh.html) | Documentation officielle sur la fonction d’activation utilisée dans les exemples. |
| [Gymnasium — API de l’environnement](https://gymnasium.farama.org/api/env/) | Source des explications sur `reset()`, `step()` et les conditions d’arrêt d’un essai. |
| [Hansen — The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772) | Tutoriel de l’auteur pour situer CMA-ES parmi les méthodes d’optimisation. |

Les articles pédagogiques facilitent la compréhension des concepts. Les publications scientifiques et les documentations officielles permettent de vérifier les méthodes et les détails techniques. Les références historiques restent utiles pour les concepts fondamentaux, tandis que les documentations doivent être consultées pour la version des outils utilisée.

## 6. Communauté et ressources de suivi

Pour continuer à suivre les technologies utilisées dans le projet, voici des ressources à consulter :

- [Gymnasium sur GitHub](https://github.com/Farama-Foundation/Gymnasium) : nouvelles versions, problèmes signalés et discussions sur les environnements.
- [MuJoCo sur GitHub](https://github.com/google-deepmind/mujoco) : évolution du moteur physique et problèmes techniques.
- [NEAT-Python sur GitHub](https://github.com/CodeReclaimers/neat-python) : implémentation Python de NEAT et suivi du projet.
- [Code Bullet sur YouTube](https://www.youtube.com/@CodeBullet) : expérimentations avec l'intelligence artificielle et les algorithmes génétiques.
- [Sebastian Lague sur YouTube](https://www.youtube.com/@SebastianLague) : expérimentations en programmation et simulation.
- [r/MachineLearning sur Reddit](https://www.reddit.com/r/MachineLearning/) : discussions autour de la recherche en apprentissage automatique.

### Vidéos complémentaires sélectionnées pour DARWIN

- Exemple de neuroévolution appliquée à un jeu vidéo. [SethBling — MarI/O](https://www.youtube.com/watch?v=qv6UVOQ0F44)
- Démonstration de la simulation d’un écosystème avec des créatures contrôlées par des réseaux neuronaux. [John Sorrentino — Evolution Simulator with Neural Networks in Unity](https://www.youtube.com/watch?v=UNNKfNqr4kc)

Ces ressources permettent de découvrir de nouvelles approches et de suivre les difficultés rencontrées par d'autres développeurs. Pour évaluer l'état de la communauté, je peux examiner les dates des dernières versions, les contributions, les discussions et les réponses aux problèmes signalés. Leur activité récente reste à vérifier régulièrement. Les vidéos et les discussions communautaires servent à découvrir des idées, mais ne remplacent pas les sources techniques originales.

## 7. Conclusion

Cette veille m'a aidé à mieux comprendre la neuroévolution et à choisir les technologies de DARWIN. En développant le projet, j'ai aussi remarqué que la fonction fitness et les paramètres de mutation jouent un rôle important dans l'apprentissage.

Par exemple, dans le deuxième exercice du laboratoire, le meilleur score est resté identique pendant 100 générations, avec des taux de mutation de 1 % et de 20 %. Cette expérience m'a permis d'observer concrètement la stagnation et de comprendre qu'augmenter la mutation ne garantit pas une amélioration.

La veille technologique ne s'arrête donc pas à la recherche initiale. Elle permet de vérifier les informations, de découvrir de nouvelles méthodes et de comparer la théorie aux résultats obtenus dans le projet.
