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

        # Initialize the prediction layer
        self.Wy = rng.normal(0, 0.1, hidden_size)
        self.by = 0.0

    def forward_step(self, x, h_prev, c_prev):
        # Combine the previous hidden state and current input
        combined = np.concatenate((h_prev, x))

        # Forget gate
        f = sigmoid(self.Wf @ combined + self.bf)

        # Input gate
        i = sigmoid(self.Wi @ combined + self.bi)

        # Candidate cell state
        c_candidate = np.tanh(self.Wc @ combined + self.bc)

        # Update cell state
        c = f * c_prev + i * c_candidate

        # Output gate
        o = sigmoid(self.Wo @ combined + self.bo)

        # Update hidden state
        h = o * np.tanh(c)

        cache = {
            "combined": combined,
            "h_prev": h_prev,
            "c_prev": c_prev,
            "f": f,
            "i": i,
            "c_candidate": c_candidate,
            "o": o,
            "c": c
        }

        return h, c, cache

    def predict(self, h):
        # Convert the hidden state into one prediction
        y_pred = self.Wy @ h + self.by
        return float(y_pred)

    
    def backward_step(self, dh, dc_next, cache):
        combined = cache["combined"]
        c_prev = cache["c_prev"]
        f = cache["f"]
        i = cache["i"]
        g = cache["c_candidate"]
        o = cache["o"]
        c = cache["c"]

        # Gradient through hidden state
        tanh_c = np.tanh(c)
        do = dh * tanh_c
        dc = dh * o * (1 - tanh_c**2) + dc_next

        # Gradients through cell state
        df = dc * c_prev
        di = dc * g
        dg = dc * i
        dc_prev = dc * f

        # Gradients through activation functions
        dzf = df * f * (1 - f)
        dzi = di * i * (1 - i)
        dzg = dg * (1 - g**2)
        dzo = do * o * (1 - o)

        # Weight and bias gradients
        grads = {
            "Wf": np.outer(dzf, combined),
            "Wi": np.outer(dzi, combined),
            "Wc": np.outer(dzg, combined),
            "Wo": np.outer(dzo, combined),
            "bf": dzf,
            "bi": dzi,
            "bc": dzg,
            "bo": dzo,
        }

        # Propagate gradients to previous time step
        dcombined = (
            self.Wf.T @ dzf
            + self.Wi.T @ dzi
            + self.Wc.T @ dzg
            + self.Wo.T @ dzo
        )

        dh_prev = dcombined[:self.hidden_size]

        return dh_prev, dc_prev, grads
