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

    def forward_sequence(self, input_window):
        """Predict the next value from a window of scalar or feature-vector readings."""
        # Start with an empty memory: all zeros
        hidden_state = np.zeros(self.hidden_size)
        cell_state = np.zeros(self.hidden_size)

        # Save every time step's numbers, because the backward pass needs them
        saved_cache = []

        # Walk through the window one hour at a time
        for reading in input_window:
            x = np.atleast_1d(reading)
            hidden_state, cell_state, cache = self.forward_step(x, hidden_state, cell_state)
            saved_cache.append(cache)

        # Turn the last hidden state into the next-hour prediction
        prediction = self.predict(hidden_state)

        return prediction, hidden_state, saved_cache

    def backward_sequence(self, prediction, actual_value, final_hidden_state, saved_caches):
        # How fast the loss changes when the prediction changes
        prediction_error_slope = 2 * (prediction - actual_value)

        # Start every gradient at zero (the "bucket" we will add into)
        gradients = {}
        for name in ["Wf", "Wi", "Wc", "Wo", "bf", "bi", "bc", "bo"]:
            gradients[name] = np.zeros_like(getattr(self, name))

        # Gradients for the prediction layer
        gradients["Wy"] = prediction_error_slope * final_hidden_state
        gradients["by"] = prediction_error_slope

        # The error enters the last hidden state first
        dh = self.Wy * prediction_error_slope
        dc = np.zeros(self.hidden_size)

        # Walk backward through time, adding up each step's gradients
        for cache in reversed(saved_caches):
            dh, dc, step_gradients = self.backward_step(dh, dc, cache)
            for name in step_gradients:
                gradients[name] += step_gradients[name]

        return gradients

    def update_parameters(self, gradients, learning_rate):
        # Move every weight a small step downhill
        for name in gradients:
            current_value = getattr(self, name)
            setattr(self, name, current_value - learning_rate * gradients[name])
