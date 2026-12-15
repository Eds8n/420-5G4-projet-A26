# DARWIN — prototype de laboratoire

Chaque exercice est indépendant. Compléter uniquement le fichier contenant les TODO. Les références enseignant sont séparées : ne pas distribuer aux étudiants.

Dans chaque exercice : `python test_exercice.py`, puis `python training.py --generations 100 --output essai1`, puis `python replay.py 1 --output essai1` et `python replay.py 100 --output essai1`. Comparer scores.csv. Pour les exercices 2 et 3, ajouter `--genome genomes/depart.npy` au training.

Depuis darwin, copier les génomes locaux avec :

```bash
cp simulation/experiences/foundation_002F/generation_500.npy laboratoire/exercice_02/genomes/depart.npy
cp simulation/experiences/experience_015/generation_100.npy laboratoire/exercice_03/genomes/depart.npy
```

Les génomes ne sont pas inclus. Exercice 1 démarre aléatoirement. Exercice 2 optimise la survie, exercice 3 une fitness illustrative durée/distance/chute, pas une détection de pas. Les scores ne sont pas comparables aux anciennes expériences. L'amélioration n'est pas garantie. Les paramètres et durées doivent être validés localement.
