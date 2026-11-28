import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class LSTM:
    def __init__(self, input_size = 1, hidden_size = 4, seed = 42):
        rng = np.random.default_rng(seed)

        self.input_size = input_size
        self.hidden_size = hidden_size

        # Concatenated input: [previous hidden state, current input]
        total_size = input_size + hidden_size

        # Four sets of weights, one for each gate
        self.Wf = rng.normal(0, 0.1, (hidden_size, total_size))
        self.Wi = rng.normal(0, 0.1, (hidden_size, total_size))
        self.Wc = rng.normal(0, 0.1, (hidden_size, total_size))
        self.Wo = rng.normal(0, 0.1, (hidden_size, total_size))

        # Bias vectors
        self.bf = np.zeros(hidden_size)
        self.bi = np.zeros(hidden_size)
        self.bc = np.zeros(hidden_size)
        self.bo = np.zeros(hidden_size)