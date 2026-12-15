+++
title = "DARWIN - Algorithmes génétiques et neuroévolution"
weight = 2
[params]
  author = "Edson Eugene"
+++

# DARWIN

## Description du projet

L'idée derrière DARWIN est de faire apprendre à un humanoïde virtuel à marcher sans lui programmer directement ses mouvements.

Pour y arriver, j'utilise un réseau neuronal pour contrôler le robot et un algorithme génétique pour faire évoluer ses paramètres. Je crée plusieurs individus, je les teste et je conserve les meilleurs pour produire de nouvelles générations.

Le projet est développé en Python avec Gymnasium et MuJoCo.

## Aperçu du projet

<video width="100%" autoplay loop muted playsinline>
    <source src="./images/humanoide.webm" type="video/webm">
</video>

Voici un aperçu du robot pendant son apprentissage. Il arrive à se déplacer, mais il a encore de la difficulté à garder son équilibre.

## Objectifs

À travers ce projet, je cherche à comprendre :

- Le fonctionnement des algorithmes génétiques et des réseaux neuronaux.
- Comment un robot peut apprendre à se déplacer.
- Comment évaluer les performances d'un individu.
- Pourquoi certaines méthodes fonctionnent mieux que d'autres.

## Problématique

Est-il possible d'apprendre à un robot à marcher sans lui expliquer comment faire ?

## Expérimentations

Au cours du projet, j'ai testé plusieurs méthodes : les algorithmes génétiques classiques, les mutations adaptatives, les réseaux neuronaux avec mémoire, les îlots génétiques, CMA-ES et NEAT.

Chaque expérience me permet de tester une nouvelle idée, de comparer les résultats et de mieux comprendre les difficultés du robot.

## Contenu du projet

- **Notes de cours** : les concepts nécessaires pour comprendre la neuroévolution.
- **Veille technologique** : les recherches et les ressources liées au projet.
- **Laboratoire pratique** : trois exercices pour mettre en pratique les concepts.

## État actuel du projet

Pour le moment, le robot n'arrive pas encore à marcher de manière stable et autonome. Certaines expériences lui ont toutefois permis de rester debout plus longtemps et de se déplacer davantage.

Mon objectif n'est pas seulement de le faire marcher, mais aussi de comprendre comment il apprend et pourquoi il rencontre certaines difficultés.
