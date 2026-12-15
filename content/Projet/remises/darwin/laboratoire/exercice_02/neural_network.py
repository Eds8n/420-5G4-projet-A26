import numpy as np


class NeuralNetwork:

    def __init__(self, input_size, output_size, hidden_size=16):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Poids des connexions entre les neurones
        # TODO : Initialiser w1, w2, b1 et b2.
        raise NotImplementedError("À compléter")

    #Prends un decision
    # Fonction d'activation tanh()

    def forward(self, observation):
        # Limiter les valeurs extrêmes des observations
        # TODO : Calculer les sorties avec tanh, y compris sur les observations.
        raise NotImplementedError("À compléter")

    # extraire l'ADN numerique
    def get_genome(self):
        # Transformer le réseau en ADN numérique
        # TODO : Concaténer w1, b1, w2, b2.
        raise NotImplementedError("À compléter")

    # modifier l'ADN numerique
    def set_genome(self, genome):
        # Reconstruire le réseau à partir de son ADN
        genome = np.asarray(genome, dtype=float)


        # Poids des connexions neuronales w1, w2
        # Biais des neurones b1, b2
        
        if genome.size != self.get_genome().size:
            raise ValueError("Taille du génome incorrecte")

        start = 0

        end = start + self.input_size * self.hidden_size
        self.w1 = genome[start:end].reshape(
            self.input_size, self.hidden_size
        )

        start = end
        end = start + self.hidden_size
        self.b1 = genome[start:end]

        start = end
        end = start + self.hidden_size * self.output_size
        self.w2 = genome[start:end].reshape(
            self.hidden_size, self.output_size
        )

        start = end
        self.b2 = genome[start:].copy()
