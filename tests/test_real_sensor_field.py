"""Synthetic release and readout protocol checks."""
import argparse
import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from experiments.real_sensors import train_real_sensor_holdout as temporal
from visualization import viz_real_sensor_holdout as temporal_plots
import torch
from experiments.real_sensors import run_real_sensor_field_pipeline as pipeline
from experiments.real_sensors import train_real_sensor_field_holdout as training
from experiments.real_sensors.run_real_sensor_field_holdout_all import aggregate, verify_request
from visualization.viz_real_sensor_field_holdout import plot_comparison, load_predictions, report_reference_metrics


SENSORS = [f"p{i}" for i in range(9)]
COORDS = [[0.15 + (i % 3) * 0.35, 0.15 + (i // 3) * 0.35] for i in range(9)]


def synthetic_inputs(root, count=9):
    layout = root / "layout.json"
    layout.write_text(json.dumps({"sensors": [
        {"id": name, "xy": xy} for name, xy in zip(SENSORS[:count], COORDS)
    ]}), encoding="utf-8")
    data = root / "synthetic.csv"
    rows = [dict(experiment_id=f"e{exp}", time_sec=t, wind_direction_deg=30, wind_speed=.1,
                 **{f"gas_{s}_rel": .01 * (t + i + exp) for i, s in enumerate(SENSORS[:count])})
            for exp in range(4) for t in range(12)]
    training.write_csv(data, rows)
    return layout, data

class FieldProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_split_keeps_complete_releases_together(self):
        releases = list(range(10))
        self.assertEqual(training.default_split(reversed(releases)), (releases[:7], [7], [8, 9]))
        with self.assertRaisesRegex(ValueError, "unique"):
            training.default_split(releases + [0])

    def test_amp_overflow_retries_without_corrupting_weights(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=.1)
        scaler = torch.amp.GradScaler('cpu', init_scale=1024.)
        handle = parameter.register_hook(lambda gradient: torch.full_like(gradient, float('inf')))
        with redirect_stdout(io.StringIO()):
            self.assertFalse(training.backward_step(parameter.square(), optimizer, scaler, [parameter], 1.))
        self.assertEqual(float(parameter), 1.)
        self.assertIsNone(parameter.grad)
        self.assertEqual(scaler.get_scale(), 512.)
        handle.remove()
        self.assertTrue(training.backward_step(parameter.square(), optimizer, scaler, [parameter], 1.))
        self.assertLess(float(parameter), 1.)
        self.assertTrue(torch.isfinite(parameter))

    def test_fp32_nonfinite_gradients_still_fail(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=.1)
        handle = parameter.register_hook(lambda gradient: torch.full_like(gradient, float('inf')))
        with self.assertRaises(RuntimeError):
            training.backward_step(parameter.square(), optimizer, training.make_grad_scaler(False), [parameter], 1.)
        handle.remove()
        self.assertEqual(float(parameter), 1.)

    def test_code_update_does_not_allow_data_or_config_changes(self):
        old = dict(command=['--lr', '.001'], input_sha256='data', init_sha256='', code_sha256='old')
        new = dict(old, code_sha256='new')
        self.assertFalse(verify_request(old, old))
        with self.assertRaises(ValueError):
            verify_request(old, new)
        self.assertTrue(verify_request(old, new, True))
        with self.assertRaises(ValueError):
            verify_request(old, dict(new, input_sha256='other'), True)
        with self.assertRaises(ValueError):
            verify_request(old, dict(new, command=['--lr','.002']), True)

    def model(self, name='resnet'):
        return training.FieldToSensorReadoutModel(name, 16, 8, 1, 4, False,
                                                 input_fill='idw', node_features='concentration_only',
                                                 sensor_coords=COORDS)

    def test_hidden_values_cannot_change_predictions(self):
        model = self.model().eval()
        mask = torch.zeros(2, 3, 9)
        mask[..., :5] = 1
        values = torch.randn_like(mask)
        changed = values.clone()
        changed[..., 5:] = 999
        wind = torch.randn(2, 3, 2)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(values, mask, wind), model(changed, mask, wind)))

    def test_idw_constant_input_and_observation_mask(self):
        model = self.model()
        mask = torch.zeros(1, 2, 9)
        mask[..., :3] = 1
        grid = model.build_grid(torch.full_like(mask, .6), mask, torch.zeros(1, 2, 2))
        self.assertTrue(torch.allclose(grid[:, :, 1], torch.full_like(grid[:, :, 1], .6)))
        self.assertEqual(grid[:, :, 0].sum().item(), 6)

    def test_bilinear_readout_on_affine_field(self):
        model = self.model()
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 16), torch.linspace(0, 1, 16), indexing='ij')
        field = (2 * xx + 3 * yy).reshape(1, 1, 1, 16, 16)
        expected = 2*model.coords_model[:, 0] + 3*model.coords_model[:, 1]
        self.assertTrue(torch.allclose(model.read_sensor_points(field)[0, 0], expected, atol=1e-6))

    def check_backbone_backward(self, name):
        model = self.model(name)
        mask = torch.zeros(1, 2, 9)
        mask[..., :5] = 1
        pred = model(torch.randn_like(mask), mask, torch.zeros(1, 2, 2))
        self.assertEqual(tuple(pred.shape), (1, 2, 9))
        pred.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_resnet_backward(self):
        self.check_backbone_backward('resnet')

    def test_recfno_backward(self):
        try:
            self.check_backbone_backward('recfno')
        except ImportError as exc:
            cause = exc.__cause__
            if isinstance(cause, ModuleNotFoundError) and cause.name == 'RecFNO':
                self.skipTest('Optional RecFNO implementation not installed')
            raise

    def test_single_run_statistics_and_invalid_values(self):
        row = dict(model='lift', observed_count=8, seed=42, mask_seed=0, status='done',
                   reconstructed_count=1, test_mae=.1, test_rmse=.2, test_pearson=.8)
        result = aggregate([row], ['lift'], [8], 1)[0]
        self.assertEqual(result['rmse_std'], '')
        self.assertNotIn('±', result['rmse_mean_std'])
        with self.assertRaises(RuntimeError):
            aggregate([row], ['lift'], [8], 2)
        with self.assertRaises(ValueError):
            aggregate([dict(row, test_rmse=float('nan'))], ['lift'], [8], 1)

    def test_resume_cache_and_config_guard(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            layout, data = synthetic_inputs(root)
            args = argparse.Namespace(input=data, layout=layout, outdir=root/'run', model='resnet', observed_count=5,
                seed=42, mask_seed=0, grid_size=16, seq_len=2, stride=2, eval_stride=2,
                epochs=2, batch_size=2, embed_dim=8, depth=1, modes=4, lr=.001,
                weight_decay=1e-5, loss='huber', delta_loss_weight=.8, observed_loss_weight=.05,
                grad_clip=1., test_ratio=.2, val_ratio=.1,
                num_workers=0, device='cpu', init_checkpoint=None, amp=False, no_gradient_checkpointing=True,
                input_fill='idw', node_features='concentration_only', wind_convention='image_flow',
                save_predictions=True, resume=False, progress_every=25, early_stop_start_epoch=20, early_stop_patience=15)
            original_save = training.atomic_save
            def stop_after_epoch(payload, path):
                original_save(payload, path)
                if path.name == 'latest.pth':
                    raise InterruptedError('simulated interruption')
            with patch.object(training, 'atomic_save', stop_after_epoch):
                with self.assertRaises(InterruptedError):
                    training.train(args)
            with self.assertRaises(FileExistsError):
                training.train(args)
            args.resume = True
            result = training.train(args)
            state = torch.load(args.outdir/'latest.pth', weights_only=False)
            self.assertEqual([r['epoch'] for r in state['history']], [1, 2])
            self.assertEqual(state['epoch'], 2)
            cached = load_predictions(data, result, torch.device("cpu"), reuse_predictions=True)
            direct = load_predictions(data, result, torch.device("cpu"))
            torch.testing.assert_close(cached["pred"], direct["pred"])
            self.assertEqual(cached['pred'].shape[-1], 9)
            report_reference_metrics(data, [result], root)
            self.assertTrue((root/'reference_metrics_obs5.csv').exists())
            args.lr *= 2
            with self.assertRaises(ValueError):
                training.train(args)

    def test_synthetic_cpu_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            layout, data = synthetic_inputs(root, count=4)
            output = root / "run"
            args = ["pipeline", "--layout", str(layout), "--input", str(data), "--outroot", str(output),
                    "--models", "resnet", "--observed-counts", "2", "--epochs", "1", "--seq-len", "2",
                    "--grid-size", "16", "--embed-dim", "8", "--depth", "1", "--device", "cpu"]
            with patch.object(sys, "argv", args):
                pipeline.main()
                with self.assertRaises(FileExistsError):
                    pipeline.main()
            summary = output / "runs" / "all_summary.csv"
            with summary.open(encoding="utf-8-sig", newline="") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["reconstructed_count"], "2")
            self.assertEqual(row["status"], "done")
            self.assertFalse(list(output.rglob("test_predictions.pt")))
            self.assertFalse(list(output.rglob("*audit*.csv")))
            self.assertFalse(list(output.rglob("*.png")))

    def test_temporal_checkpoint_uses_layout_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            layout, data = synthetic_inputs(root, count=4)
            output = root / "temporal"
            args = ["trainer", "--layout", str(layout), "--input", str(data), "--outdir", str(output),
                    "--model", "gru", "--observed-count", "2", "--epochs", "1", "--seq-len", "4",
                    "--stride", "2", "--eval-stride", "2", "--hidden-dim", "8", "--device", "cpu"]
            with patch.object(sys, "argv", args):
                temporal.main()
                with self.assertRaises(FileExistsError):
                    temporal.main()

            def predict():
                return temporal_plots.load_model_predictions(data, root, "gru", 2, 42,
                                                            torch.device("cpu"), run_dir=output)

            result = predict()
            self.assertEqual(tuple(result["pred"].shape), (5, 4, 4))
            self.assertEqual(result["dataset"].sensors, SENSORS[:4])
            self.assertEqual(result["test_experiments"], ["e3"])
            with data.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                predict()

    def test_figure_audit_preserves_raw_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = argparse.Namespace(hidden=[8], sensors=SENSORS, index=[('test_a', 0), ('test_a', 8)])
            true = torch.linspace(-.5, .5, 144).reshape(2, 8, 9)
            mask = torch.zeros_like(true)
            mask[..., 8] = 1
            results = [dict(model=n, pred=true+.01*(i+1), true=true, mask=mask, dataset=data)
                       for i,n in enumerate(('lift', 'lmo', 'recfno', 'resnet'))]
            original = results[0]['pred'].clone()
            plot_comparison(results, root, 1, save_audit=True)
            self.assertTrue(torch.equal(original, results[0]['pred']))
            with (root/'curve_audit_obs8_result.csv').open(encoding='utf-8-sig', newline='') as stream:
                audit = list(csv.DictReader(stream))
            self.assertEqual(len(audit), 32)
            for row in audit:
                self.assertEqual(row['selection'], 'fixed_index')
                self.assertEqual(row['sample_index'], '1')
                self.assertEqual(float(row['display_prediction']), float(row['raw_prediction']))
            self.assertEqual(len(list(root.glob('*.png'))), 2)


if __name__ == '__main__':
    unittest.main()
