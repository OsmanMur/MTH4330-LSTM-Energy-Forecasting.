
"""NumPy implementation of the Adam optimizer."""

import numpy as np


class Adam:
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # First and second moment estimates
        self.m = {}
        self.v = {}

        # Number of parameter updates
        self.t = 0

    def step(self, model, gradients):
        self.t += 1
        for name, gradient in gradients.items():
            parameter = getattr(model, name)
            gradient = np.asarray(gradient, dtype=np.float64)

            # Initialize optimizer state
            if name not in self.m:
                self.m[name] = np.zeros_like(gradient)
                self.v[name] = np.zeros_like(gradient)

            # Update first moment
            self.m[name] = (
                self.beta1 * self.m[name]
                + (1 - self.beta1) * gradient
            )

            # Update second moment
            self.v[name] = (
                self.beta2 * self.v[name]
                + (1 - self.beta2) * gradient**2
            )

            # Bias correction
            m_hat = self.m[name] / (1 - self.beta1**self.t)
            v_hat = self.v[name] / (1 - self.beta2**self.t)

            # Update the parameter
            updated = parameter - (
                self.learning_rate
                * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )

            if np.isscalar(parameter):
                updated = float(updated)

            setattr(model, name, updated)
