
"""Verify the NumPy Adam optimizer against PyTorch."""

import unittest

import numpy as np
import torch

from src.lstm import LSTM
from src.optimizers import Adam


class TestAdam(unittest.TestCase):

    def test_adam_matches_pytorch(self):
        parameter_names = [
            "Wf", "Wi", "Wc", "Wo",
            "bf", "bi", "bc", "bo",
            "Wy", "by",
        ]

        configurations = [
            (4, 0.001, 42),
            (8, 0.003, 123),
            (16, 0.01, 21),
        ]

        for hidden_size, learning_rate, seed in configurations:
            with self.subTest(
                hidden_size=hidden_size,
                learning_rate=learning_rate,
                seed=seed,
            ):
                rng = np.random.default_rng(seed)

                model = LSTM(
                    input_size=1,
                    hidden_size=hidden_size,
                    seed=seed,
                )

                optimizer = Adam(
                    learning_rate=learning_rate
                )

                # Copy NumPy parameters into PyTorch.
                reference_parameters = {
                    name: torch.nn.Parameter(
                        torch.tensor(
                            getattr(model, name),
                            dtype=torch.float64,
                        )
                    )
                    for name in parameter_names
                }

                reference_optimizer = torch.optim.Adam(
                    reference_parameters.values(),
                    lr=learning_rate,
                    betas=(0.9, 0.999),
                    eps=1e-8,
                    foreach=False,
                )

                max_parameter_error = 0.0
                max_moment_error = 0.0

                # Compare 100 consecutive optimizer updates.
                for step in range(1, 101):
                    gradients = {}
                    reference_optimizer.zero_grad()
                    for name in parameter_names:
                        parameter = np.asarray(
                            getattr(model, name)
                        )

                        gradient = rng.normal(
                            loc=0.0,
                            scale=0.1,
                            size=parameter.shape,
                        )

                        gradients[name] = gradient
                        reference_parameters[name].grad = (
                            torch.tensor(
                                gradient,
                                dtype=torch.float64,
                            )
                        )

                    # Apply identical gradients
                    optimizer.step(model, gradients)
                    reference_optimizer.step()

                    self.assertEqual(optimizer.t, step)

                    for name in parameter_names:
                        actual = np.asarray(
                            getattr(model, name)
                        )

                        expected = (
                            reference_parameters[name]
                            .detach().numpy()
                        )

                        # Compare updated parameters
                        np.testing.assert_allclose(
                            actual,
                            expected,
                            rtol=1e-9,
                            atol=1e-10,
                            err_msg=(
                                f"Parameter mismatch: "
                                f"{name}, step {step}"
                            ),
                        )

                        max_parameter_error = max(
                            max_parameter_error,
                            float(
                                np.max(
                                    np.abs(actual - expected)
                                )
                            ),
                        )

                        # Compare optimizer internal state
                        state = reference_optimizer.state[
                            reference_parameters[name]
                        ]

                        expected_m = (
                            state["exp_avg"].detach().numpy()
                        )

                        expected_v = (
                            state["exp_avg_sq"].detach().numpy()
                        )

                        np.testing.assert_allclose(
                            optimizer.m[name],
                            expected_m,
                            rtol=1e-9,
                            atol=1e-10,
                        )

                        np.testing.assert_allclose(
                            optimizer.v[name],
                            expected_v,
                            rtol=1e-9,
                            atol=1e-10,
                        )

                        self.assertEqual(
                            int(state["step"].item()),
                            step,
                        )

                        max_moment_error = max(
                            max_moment_error,
                            float(np.max(np.abs(
                                optimizer.m[name] - expected_m
                            ))),
                            float(np.max(np.abs(
                                optimizer.v[name] - expected_v
                            ))),
                        )

                print(
                    f"\nHidden={hidden_size}, "
                    f"LR={learning_rate}, "
                    f"Steps=100, "
                    f"Max parameter error="
                    f"{max_parameter_error:.3e}, "
                    f"Max moment error="
                    f"{max_moment_error:.3e}"
                )


if __name__ == "__main__":
    unittest.main()
