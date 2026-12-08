
+++
title = "DARWIN - Algorithmes génétiques et neuroévolution"
weight = 2
[params]
  author = "Edson Eugene"
+++

# DARWIN

## Description du projet

Ce projet porte sur les **algorithmes génétiques** et la **neuroévolution**, appliqués à un problème concret : faire apprendre à un humanoïde virtuel à se déplacer.

L'idée générale est de ne pas programmer directement la marche. À la place, on crée une population d'individus virtuels, chacun contrôlé par un réseau neuronal.

Au fil des générations, différentes méthodes d'optimisation permettent de rechercher de meilleurs comportements.

Le projet est réalisé avec **Python**, **Gymnasium** et **MuJoCo**.

## Problématique

Comment peut-on faire émerger un comportement complexe, comme la locomotion humanoïde, sans programmer directement chaque mouvement ?

## Aperçu du projet

<video width="100%" autoplay loop muted playsinline>
    <source src="./images/humanoide.webm" type="video/webm">
</video>

*DARWIN dans son environnement de simulation. L'humanoïde tente de se déplacer, mais ne maîtrise pas encore son équilibre.*

## Objectifs

L'objectif du projet est de comprendre :

- Le fonctionnement des algorithmes génétiques.
- Le fonctionnement des réseaux neuronaux.
- L'amélioration des comportements par la neuroévolution.
- L'importance de la fonction fitness.
- Les difficultés liées à l'évolution artificielle.

## Technologies et méthodes explorées

Au cours du développement, plusieurs méthodes sont expérimentées :

- Les algorithmes génétiques classiques.
- Les mutations adaptatives.
- Les réseaux neuronaux récurrents.
- Les îlots génétiques.
- CMA-ES.
- NEAT.

Ces méthodes permettent d'explorer différentes façons d'améliorer les performances de l'humanoïde.

## Contenu

Cette remise contient trois parties :

- **Notes de cours** : découverte des concepts théoriques à travers des explications, des exemples et des illustrations.
- **Veille technologique** : exploration des technologies et des méthodes utilisées.
- **Atelier pratique** : expérimentation des algorithmes génétiques et de la neuroévolution.

## État actuel du projet

Les expériences réalisées ont permis d'observer des améliorations dans la stabilité et les déplacements de l'humanoïde.

Cependant, une marche stable et autonome reste à démontrer.

DARWIN est avant tout un projet expérimental permettant de comprendre comment des comportements complexes peuvent émerger grâce à l'évolution artificielle.
