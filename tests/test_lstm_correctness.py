
"""Additional correctness tests for the NumPy LSTM."""

import unittest
import numpy as np

from src.lstm import LSTM

class TestLSTMCorrectness(unittest.TestCase):
    def test_gradients_across_configurations(self):
        configurations = [
            (1, 2, 3, 7),
            (1, 4, 24, 42),
            (1, 8, 48, 123),
            (2, 4, 5, 21),
        ]

        parameter_names = (
            "Wf", "Wi", "Wc", "Wo",
            "bf", "bi", "bc", "bo",
            "Wy", "by",
        )

        epsilon = 1e-5

        for input_size, hidden_size, seq_length, seed in configurations:
            with self.subTest(
                input_size=input_size,
                hidden_size=hidden_size,
                seq_length=seq_length,
                seed=seed,
            ):
                rng = np.random.default_rng(seed)

                model = LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    seed=seed,
                )

                window = rng.uniform(
                    0, 1, size=(seq_length, input_size)
                )

                target = float(rng.uniform(0, 1))

                prediction, hidden, caches = (
                    model.forward_sequence(window)
                )

                analytical = model.backward_sequence(
                    prediction, target, hidden, caches
                )

                max_error = 0.0

                for name in parameter_names:
                    original = getattr(model, name)
                    values = np.array(original, copy=True)
                    numerical = np.zeros_like(values)

                    try:
                        for index in np.ndindex(values.shape):

                            initial = values[index]

                            values[index] = initial + epsilon
                            setattr(
                                model, name,
                                values.item() if values.ndim == 0
                                else values
                            )

                            plus, _, _ = model.forward_sequence(window)

                            values[index] = initial - epsilon
                            setattr(
                                model, name,
                                values.item() if values.ndim == 0
                                else values
                            )

                            minus, _, _ = model.forward_sequence(window)

                            numerical[index] = (
                                (plus - target) ** 2
                                - (minus - target) ** 2
                            ) / (2 * epsilon)

                            values[index] = initial

                    finally:
                        setattr(model, name, original)

                    actual = np.asarray(analytical[name])

                    self.assertEqual(actual.shape, numerical.shape)

                    self.assertTrue(np.isfinite(actual).all())
                    self.assertTrue(np.isfinite(numerical).all())

                    error = np.max(np.abs(actual - numerical))
                    max_error = max(max_error, float(error))

                    np.testing.assert_allclose(
                        actual,
                        numerical,
                        rtol=1e-4,
                        atol=1e-8,
                        err_msg=f"Gradient mismatch for {name}",
                    )

                print(
                    f"\nInput={input_size}, "
                    f"Hidden={hidden_size}, "
                    f"Sequence={seq_length}, "
                    f"Seed={seed}, "
                    f"Max error={max_error:.3e}"
                )


if __name__ == "__main__":
    unittest.main()
