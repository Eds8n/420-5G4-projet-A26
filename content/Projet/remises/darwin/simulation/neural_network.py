import numpy as np


class NeuralNetwork:

    def __init__(self, input_size, output_size, hidden_size=16):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Poids des connexions entre les neurones
        self.w1 = np.random.randn(
            input_size, hidden_size
        ) * 0.05

        self.w2 = np.random.randn(
            hidden_size, output_size
        ) * 0.05

        # Biais des neurones
        self.b1 = np.zeros(hidden_size)
        self.b2 = np.zeros(output_size)

    #Prends un decision
    # Fonction d'activation tanh()

    def forward(self, observation):
        # Limiter les valeurs extrêmes des observations
        observation = np.tanh(observation)

        # Couche cachée
        hidden = np.tanh(
            observation @ self.w1 + self.b1
        )

        # Commandes des articulations
        output = np.tanh(
            hidden @ self.w2 + self.b2
        )

        return output

    # extraire l'ADN numerique
    def get_genome(self):
        # Transformer le réseau en ADN numérique
        return np.concatenate([
            self.w1.flatten(),
            self.b1,
            self.w2.flatten(),
            self.b2
        ])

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
