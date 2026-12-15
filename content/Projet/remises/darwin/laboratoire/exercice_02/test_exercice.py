from neural_network import NeuralNetwork
import numpy as np
b=NeuralNetwork(348,17); x=np.linspace(-1,1,348)
y=b.forward(x); assert y.shape==(17,) and np.all(np.abs(y)<=1)
g=b.get_genome(); assert g.shape==(5873,)
c=NeuralNetwork(348,17); c.set_genome(g); assert np.allclose(c.forward(x),y)
assert np.allclose(y,np.tanh(np.tanh(np.tanh(x)@b.w1+b.b1)@b.w2+b.b2))

print("Tests réussis")
