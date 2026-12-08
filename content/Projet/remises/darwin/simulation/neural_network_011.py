import numpy as np

from neural_network import NeuralNetwork as FeedForward


class NeuralNetwork:

    def __init__(self, input_size, output_size, hidden_size=16):

        self.hidden_size = hidden_size

        self.core = FeedForward(
            input_size,
            output_size,
            hidden_size
        )

        # Connexions récurrentes
        self.wr = np.zeros((hidden_size, hidden_size))

        # Mémoire à court terme
        self.memory = np.zeros(hidden_size)

        self.base_size = self.core.get_genome().size

    def reset_memory(self):
        self.memory.fill(0.0)

    def forward(self, observation):

        observation = np.tanh(observation)

        # Perception actuelle + mémoire précédente
        hidden = np.tanh(
            observation @ self.core.w1
            + self.memory @ self.wr
            + self.core.b1
        )

        # Conservation du nouvel état interne
        self.memory = hidden.copy()

        # Décision motrice
        output = np.tanh(
            hidden @ self.core.w2
            + self.core.b2
        )

        return output

    def get_genome(self):

        return np.concatenate([
            self.core.get_genome(),
            self.wr.flatten()
        ])

    def set_genome(self, genome):

        genome = np.asarray(genome, dtype=float)

        expected = self.base_size + self.hidden_size ** 2

        if genome.size != expected:
            raise ValueError("Taille du génome incorrecte")

        self.core.set_genome(
            genome[:self.base_size]
        )

        self.wr = genome[self.base_size:].reshape(
            self.hidden_size,
            self.hidden_size
        ).copy()

        self.reset_memory()

    def upgrade_genome(self, old_genome):

        old_genome = np.asarray(old_genome, dtype=float)

        if old_genome.size != self.base_size:
            raise ValueError("Ancien génome incompatible")

        return np.concatenate([
            old_genome,
            np.zeros(self.hidden_size ** 2)
        ])
