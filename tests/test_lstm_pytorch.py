
"""Verify the NumPy LSTM against PyTorch."""

import unittest

import numpy as np
import torch

from src.lstm import LSTM


class TestLSTMPyTorch(unittest.TestCase):
    def test_forward_and_backward_match_pytorch(self):
        configurations = [
            (1, 4, 4, 42),
            (1, 4, 24, 7),
            (1, 8, 48, 123),
            (1, 4, 168, 21),
        ]

        for input_size, hidden_size, seq_length, seed in configurations:
            with self.subTest(
                input_size=input_size,
                hidden_size=hidden_size,
                seq_length=seq_length,
                seed=seed,
            ):

                rng = np.random.default_rng(seed)

                # Initialize our NumPy model
                model = LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    seed=seed,
                )

                window = rng.uniform(
                    0, 1, size=(seq_length, input_size)
                )

                target = float(rng.uniform(0, 1))

                # Initialize the PyTorch reference model.
                reference = torch.nn.LSTMCell(
                    input_size=input_size,
                    hidden_size=hidden_size,
                ).double()

                # PyTorch gate order: input, forget,
                # candidate, output.
                gate_order = ("i", "f", "c", "o")

                # Separate input and recurrent weights.
                weight_ih = np.concatenate([
                    getattr(model, "W" + gate)[:, hidden_size:]
                    for gate in gate_order
                ], axis=0)

                weight_hh = np.concatenate([
                    getattr(model, "W" + gate)[:, :hidden_size]
                    for gate in gate_order
                ], axis=0)

                biases = np.concatenate([
                    getattr(model, "b" + gate)
                    for gate in gate_order
                ])

                # Copy identical parameters into PyTorch.
                with torch.no_grad():

                    reference.weight_ih.copy_(
                        torch.from_numpy(weight_ih)
                    )

                    reference.weight_hh.copy_(
                        torch.from_numpy(weight_hh)
                    )

                    reference.bias_ih.copy_(
                        torch.from_numpy(biases)
                    )

                    reference.bias_hh.zero_()

                # Identical prediction layer.
                output_weight = torch.tensor(
                    model.Wy,
                    dtype=torch.float64,
                    requires_grad=True,
                )

                output_bias = torch.tensor(
                    model.by,
                    dtype=torch.float64,
                    requires_grad=True,
                )

                # NumPy forward pass.
                prediction, hidden, caches = (
                    model.forward_sequence(window)
                )

                # NumPy backward pass.
                gradients = model.backward_sequence(
                    prediction,
                    target,
                    hidden,
                    caches,
                )

                # PyTorch forward pass.
                h = torch.zeros(
                    hidden_size, dtype=torch.float64
                )

                c = torch.zeros(
                    hidden_size, dtype=torch.float64
                )

                max_state_error = 0.0

                for t, reading in enumerate(window):
                    x = torch.from_numpy(reading)
                    h, c = reference(x, (h, c))
                    numpy_c = caches[t]["c"]
                    numpy_h = (
                        caches[t]["o"] * np.tanh(numpy_c)
                    )

                    torch_h = h.detach().numpy()
                    torch_c = c.detach().numpy()

                    np.testing.assert_allclose(
                        numpy_h, torch_h,
                        rtol=1e-9, atol=1e-10,
                    )

                    np.testing.assert_allclose(
                        numpy_c, torch_c,
                        rtol=1e-9, atol=1e-10,
                    )

                    max_state_error = max(
                        max_state_error,
                        float(np.max(np.abs(numpy_h - torch_h))),
                        float(np.max(np.abs(numpy_c - torch_c))),
                    )

                # Compare final predictions
                torch_prediction = output_weight @ h + output_bias

                np.testing.assert_allclose(
                    prediction,
                    torch_prediction.item(),
                    rtol=1e-9,
                    atol=1e-10,
                )

                # PyTorch automatic differentiation
                loss = (torch_prediction - target) ** 2
                loss.backward()

                # Reconstruct gradients in NumPy format
                torch_gradients = {}

                for index, gate in enumerate(gate_order):
                    start = index * hidden_size
                    end = start + hidden_size

                    grad_hh = (
                        reference.weight_hh.grad[start:end].detach().numpy()
                    )

                    grad_ih = (
                        reference.weight_ih.grad[start:end].detach().numpy()
                    )

                    torch_gradients["W" + gate] = (
                        np.concatenate(
                            [grad_hh, grad_ih], axis=1
                        )
                    )

                    torch_gradients["b" + gate] = (
                        reference.bias_ih.grad[start:end].detach().numpy()
                    )

                torch_gradients["Wy"] = (
                    output_weight.grad.detach().numpy()
                )

                torch_gradients["by"] = (
                    output_bias.grad.item()
                )

                # Compare all parameter gradients
                max_gradient_error = 0.0

                for name in gradients:
                    actual = np.asarray(gradients[name])
                    expected = np.asarray(torch_gradients[name])

                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=1e-8,
                        atol=1e-10,
                        err_msg=f"Gradient mismatch: {name}",
                    )

                    max_gradient_error = max(
                        max_gradient_error, float(np.max(np.abs(actual - expected))),
                    )

                print(
                    f"\nHidden={hidden_size}, "
                    f"Sequence={seq_length}, "
                    f"Max state error={max_state_error:.3e}, "
                    f"Prediction error="
                    f"{abs(prediction - torch_prediction.item()):.3e}, "
                    f"Max gradient error={max_gradient_error:.3e}"
                )

if __name__ == "__main__":
    unittest.main()
