+++
title = "Veille technologique"
weight = 2
+++

## Introduction

Avant de commencer DARWIN, je voulais mieux comprendre comment les algorithmes génétiques et les réseaux neuronaux peuvent être utilisés pour faire apprendre à un robot à marcher. Mon objectif était de trouver des explications accessibles, des sources fiables et des technologies que je pouvais utiliser dans mon projet.

## 1. Première recherche avec un LLM

### Requête initiale

Voici un exemple du type de question posée, reformulé :

> Je veux comprendre comment les algorithmes génétiques et la neuroévolution peuvent être utilisés pour apprendre à un humanoïde virtuel à marcher. Quels sont les concepts importants, les technologies à connaître et les principales difficultés ?

### Outil utilisé

- Outil : ChatGPT
- Modèle et niveau de raisonnement : GPT-6.1 — Medium (à confirmer pour la recherche initiale).

### Résultat obtenu

Cette première recherche m'a aidé à identifier les concepts importants : les algorithmes génétiques, les réseaux neuronaux, la fitness, la diversité génétique, la stagnation et la simulation physique. Cela m'a donné une direction pour approfondir le sujet.

## 2. Audit des citations et vérification

Une réponse d'un LLM ne suffit pas comme source technique. Pour mes notes de cours, j'ai retenu des ressources qui permettent de vérifier les notions utilisées dans DARWIN.

| Ressource | Ce qu'elle permet de vérifier |
|---|---|
| [Accromath — Algorithmes génétiques](https://accromath.uqam.ca/2019/10/algorithmes-genetiques/) | Sélection, croisement et mutation |
| [Google — Réseaux de neurones](https://developers.google.com/machine-learning/crash-course/neural-networks?hl=fr) | Couches et fonctions d'activation |
| [Stanley et Miikkulainen — NEAT (2002)](https://pubmed.ncbi.nlm.nih.gov/12180173/) | Évolution de la structure des réseaux neuronaux |
| [Gymnasium — Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) | Observations, actions et simulation |

Ces références permettent de distinguer les concepts théoriques des choix d'implémentation propres à DARWIN. Les exemples de code des notes de cours sont adaptés du projet, et non copiés de ces publications.

## 3. Comparaison avec une recherche manuelle

Le LLM est pratique pour obtenir une vue d'ensemble du sujet. Par contre, pour connaître les dimensions des observations, les limites des actions ou le fonctionnement de la simulation, la documentation officielle est plus adaptée.

Par exemple, dans mon projet, le réseau reçoit 348 observations et produit 17 commandes. Ce sont des détails importants pour programmer le réseau neuronal et communiquer avec le simulateur.

## 4. Source pivot

La source principale pour la simulation est la [documentation de Gymnasium sur Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/). Elle est directement liée à l'environnement que j'utilise dans DARWIN.

MuJoCo est le moteur physique qui permet de simuler les articulations, la gravité et les collisions. Sa [documentation officielle](https://mujoco.readthedocs.io/en/stable/) est une ressource complémentaire.

## 5. Corpus retenu pour les notes de cours

J'ai retenu les quatre références présentées dans la section 2. Elles couvrent les concepts de base, les réseaux neuronaux, un exemple de recherche en neuroévolution et l'environnement de simulation.

Pour les opérations sur les tableaux et les matrices, la [documentation de NumPy](https://numpy.org/doc/stable/) constitue aussi une ressource complémentaire.

## 6. Communauté et ressources de suivi

Pour continuer à suivre les technologies utilisées dans le projet, voici deux dépôts qui peuvent être utiles :

- [Gymnasium sur GitHub](https://github.com/Farama-Foundation/Gymnasium)
- [MuJoCo sur GitHub](https://github.com/google-deepmind/mujoco)

Ils permettent de consulter les mises à jour, les problèmes signalés et les discussions autour des outils.

## 7. Conclusion

Cette veille m'a aidé à mieux comprendre la neuroévolution et à choisir les technologies de DARWIN. En développant le projet, j'ai aussi remarqué que la fonction fitness et les paramètres de mutation jouent un rôle important dans l'apprentissage.

Par exemple, dans le deuxième exercice du laboratoire, le meilleur score est resté identique pendant 100 générations, avec des taux de mutation de 1 % et de 20 %. Cette expérience m'a permis d'observer concrètement la stagnation et de comprendre qu'augmenter la mutation ne garantit pas une amélioration.
