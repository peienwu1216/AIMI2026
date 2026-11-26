import argparse

import numpy as np
import torch

from cv_train import Loss, augment, class_weights, make_folds
from ensemble import assign, spec_test_counts, tune_bias


def test_folds_are_stratified_and_keep_duplicates_together():
    labels = np.array([0] * 40 + [1] * 40 + [2] * 15 + [3] * 5)
    groups = np.arange(len(labels))
    groups[1] = groups[0]  # an exact duplicate pair
    folds = make_folds(labels, groups, 5, seed=0)
    assert folds[0] == folds[1]
    # Exact placement differs across scikit-learn versions (hence --folds-file); balance does not.
    for c in range(4):
        per_fold = np.bincount(folds[labels == c], minlength=5)
        assert per_fold.max() - per_fold.min() <= max(2, round(0.25 * per_fold.sum()))
    assert len(set(folds[labels == 3])) >= 4


def test_assignment_respects_counts_and_prefers_likely_labels():
    logp = np.log(np.array([[0.9, 0.1, 0, 0], [0.6, 0.4, 0, 0], [0.2, 0.8, 0, 0], [0.1, 0.1, 0.1, 0.7]]) + 1e-9)
    pred = assign(logp, [1, 2, 0, 1])
    assert pred.tolist() == [0, 1, 1, 3]


def test_spec_counts_match_published_test_distribution():
    assert spec_test_counts(1182).tolist() == [315, 556, 299, 12]


def test_bias_tuning_never_lowers_in_sample_score():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    logp = np.log(rng.dirichlet(np.ones(4), 300))
    _, tuned = tune_bias(logp, y)
    from ensemble import macro_f1
    assert tuned >= macro_f1(y, logp.argmax(1))


def test_augment_keeps_shape_and_range():
    args = argparse.Namespace(rotate=10, scale=0.1, translate=0.05, hflip=0.5, brightness=0.1,
                              contrast=0.1, gamma=0.1, erase=0.5)
    x = torch.rand(6, 1, 32, 32)
    out = augment(x, args)
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1


def test_weighted_smoothed_loss_matches_cross_entropy_without_options():
    logits, target = torch.randn(8, 4), torch.randint(0, 4, (8,))
    plain = Loss(torch.ones(4), 0.0, 0.0)(logits, target)
    assert torch.allclose(plain, torch.nn.functional.cross_entropy(logits, target), atol=1e-6)
    weights = class_weights(np.array([0] * 10 + [1] * 10 + [2] * 10 + [3]), 0.5)
    assert weights[3] > weights[0]


def test_preprocessing_modes_produce_requested_square(tmp_path):
    from PIL import Image
    from cache_images import equalize_image, load
    path = tmp_path / "wide.png"
    Image.fromarray((np.arange(60 * 100) % 251).astype(np.uint8).reshape(60, 100)).save(path)
    for resize in ("stretch", "crop", "pad"):
        for eq in ("none", "he", "clahe"):
            image, digest = load((str(path), 32, resize, eq))
            assert image.shape == (32, 32) and image.dtype == np.uint8 and len(digest) == 64
    padded, _ = load((str(path), 32, "pad", "none"))
    assert padded[0].max() == 0 and padded[-1].max() == 0  # letterbox bars above and below a wide image
    flat = Image.fromarray(np.full((8, 8), 7, np.uint8))
    assert np.asarray(equalize_image(flat, "none")).max() == 7
