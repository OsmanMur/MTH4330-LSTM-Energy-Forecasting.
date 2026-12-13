"""Check NumPy LSTM gradients with central finite differences."""

import unittest

import numpy as np

from src.lstm import LSTM


class TestLSTMGradients(unittest.TestCase):
    def test_backward_sequence_matches_finite_differences(self):
        model = LSTM(input_size=1, hidden_size=4, seed=42)
        input_window = np.array([0.15, 0.70, 0.35, 0.85], dtype=np.float64)
        target = 0.40
        step = 1e-5
        atol = 1e-8
        rtol = 1e-4
        parameter_names = ("Wf", "Wi", "Wc", "Wo", "bf", "bi", "bc", "bo", "Wy", "by")

        prediction, hidden_state, caches = model.forward_sequence(input_window)
        analytical_gradients = model.backward_sequence(
            prediction, target, hidden_state, caches
        )

        print("\nParameter    Max absolute error    Max relative error")
        for name in parameter_names:
            with self.subTest(parameter=name):
                original = getattr(model, name)
                perturbed = np.array(original, copy=True)
                numerical = np.empty_like(perturbed)

                try:
                    for index in np.ndindex(perturbed.shape):
                        value = perturbed[index]
                        perturbed[index] = value + step
                        setattr(model, name, perturbed.item() if np.isscalar(original) else perturbed)
                        plus, _, _ = model.forward_sequence(input_window)

                        perturbed[index] = value - step
                        setattr(model, name, perturbed.item() if np.isscalar(original) else perturbed)
                        minus, _, _ = model.forward_sequence(input_window)

                        numerical[index] = ((plus - minus) * (plus + minus - 2 * target)) / (2 * step)
                        perturbed[index] = value
                finally:
                    setattr(model, name, original)

                analytical = np.asarray(analytical_gradients[name])
                self.assertEqual(analytical.shape, numerical.shape)
                absolute_error = np.abs(analytical - numerical)
                # Use a symmetric scale with a floor for near-zero gradients.
                scale = np.maximum(np.maximum(np.abs(analytical), np.abs(numerical)), atol)
                relative_error = absolute_error / scale
                self.assertLess(
                    relative_error.max(),
                    1e-5,
                    f"{name}: Relative gradient error exceeds threshold",
                )
                print(f"{name:<12} {absolute_error.max():>18.3e} {relative_error.max():>21.3e}")

                self.assertTrue(np.isfinite(analytical).all(), f"{name}: non-finite analytical gradient")
                self.assertTrue(np.isfinite(numerical).all(), f"{name}: non-finite numerical gradient")
                np.testing.assert_allclose(
                    analytical, numerical, rtol=rtol, atol=atol,
                    err_msg=f"{name}: BPTT differs from central finite differences",
                )
