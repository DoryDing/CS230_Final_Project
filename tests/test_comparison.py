"""Small synthetic unit tests. No downloads, dataset access, or experiment runs.
Run explicitly with: python -m unittest discover -s tests -p test_comparison.py
"""
import unittest
import torch
from comparison.model import ComparisonModel
from comparison.losses import losses
from comparison.dataset import collate, forward_inputs
from comparison.metrics import choose_threshold, classification_metrics


def sample(n=6, label=1):
    return dict(a=torch.randn(n, 12), b=torch.randn(n, 12), ca=torch.randn(n, 6), cb=torch.randn(n, 6),
                grid_a=(2, n // 2), grid_b=(2, n // 2), label=float(label), category=0 if label else -1,
                target=torch.ones(n) * label, roi=torch.ones(n), row={'pair_id': 'unit'})

class ComparisonTests(unittest.TestCase):
    def test_padding_does_not_change_predictions(self):
        torch.manual_seed(3)
        model = ComparisonModel(dim=12, width=16, heads=4, dropout=0).eval()
        a, other = sample(4), sample(8)
        with torch.no_grad():
            alone = model(**forward_inputs(collate([a]), 'cpu'))
            padded = model(**forward_inputs(collate([a, other]), 'cpu'))
        torch.testing.assert_close(alone['error'][0], padded['error'][0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(alone['heatmap'][0], padded['heatmap'][0, :4], atol=1e-5, rtol=1e-5)

    def test_annotations_do_not_enter_inference(self):
        batch = collate([sample()])
        model = ComparisonModel(dim=12, width=16, heads=4, dropout=0).eval()
        with torch.no_grad():
            before = model(**forward_inputs(batch, 'cpu'))['error']
            batch['roi'].zero_()
            batch['target'].zero_()
            batch['label'].zero_()
            after = model(**forward_inputs(batch, 'cpu'))['error']
        torch.testing.assert_close(before, after)

    def test_all_normal_batch_is_finite(self):
        batch = collate([sample(label=0), sample(label=0)])
        model = ComparisonModel(dim=12, width=16, heads=4)
        output = model(**forward_inputs(batch, 'cpu'))
        loss, terms = losses(output, batch, {'type': 1, 'mask': 1, 'contrast': .1, 'margin': .5}, 'cpu')
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(terms['type'].detach().item(), 0)
        loss.backward()
        self.assertIsNotNone(model.heatmap.weight.grad)

    def test_contrastive_loss_reaches_trainable_features(self):
        batch = collate([sample(label=0), sample(label=1)])
        model = ComparisonModel(dim=12, width=16, heads=4)
        output = model(**forward_inputs(batch, 'cpu'))
        _, terms = losses(output, batch, {'type': 0, 'mask': 0, 'contrast': 1, 'margin': 1}, 'cpu')
        terms['contrast'].backward()
        grad = model.region[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0)

    def test_whole_grid_orientation_checked(self):
        batch = collate([sample(6)])
        batch['grid_b'] = torch.tensor([[3, 2]])
        model = ComparisonModel(dim=12, width=16, heads=4, matching='same_position')
        with self.assertRaises(ValueError):
            model(**forward_inputs(batch, 'cpu'))

    def test_threshold_selected_on_validation_only(self):
        threshold = choose_threshold([0, 0, 1, 1], [.1, .2, .7, .9])
        result = classification_metrics([0, 1], [.15, .8], threshold)
        self.assertEqual(result['F1'], 1)
        self.assertEqual(result['threshold'], threshold)

if __name__ == '__main__':
    unittest.main()
