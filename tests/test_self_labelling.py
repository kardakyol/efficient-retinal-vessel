import numpy as np

from retinal_selflabel.selflabel.self_labelling import SpatialExpansionManager


def manager():
    return SpatialExpansionManager([(100, 120)], [[(40, 40, 20)]], expand_px=8)


def test_ring_touches_the_labelled_region_and_stays_outside_it():
    m = manager()
    ring = m.get_expansion_ring(0)
    assert ring.sum() > 0
    assert not np.any(ring & m.labelled_masks[0])
    rows, cols = np.nonzero(ring)
    assert rows.min() == 40 - 8 and rows.max() == 59 + 8
    assert cols.min() == 40 - 8 and cols.max() == 59 + 8


def test_only_confident_pixels_are_added():
    m = manager()
    ring = m.get_expansion_ring(0)
    logits = np.zeros((100, 120), np.float32)
    logits[:, :60] = 3.0   # sure vessel on the left
    logits[:50, 60:] = -3.0  # sure background at the top right, the rest is unsure
    before = m.get_coverage()
    stats = m.update_with_pseudo_labels(0, ring, 1 / (1 + np.exp(-logits)), logits)
    added = (m.labelled_masks[0] > 0) & (m.is_real_gt[0] == 0)
    assert stats["confident_pixels"] == added.sum() == (ring.astype(bool) & (np.abs(logits) > 1)).sum()
    assert m.get_coverage() > before
    assert np.all(m.pseudo_labels[0][added & (logits > 0)] == 1)
    assert np.all(m.pseudo_labels[0][added & (logits < 0)] == 0)


def test_annotated_pixels_keep_the_real_label():
    m = manager()
    truth = np.zeros((100, 120), np.float32)
    truth[45:50, 45:50] = 1
    m.pseudo_labels[0][:] = 1 - truth
    m.labelled_masks[0][:] = 1
    combined = m.get_combined_mask(0, truth)
    assert np.array_equal(combined[40:60, 40:60], truth[40:60, 40:60])
    weights = m.get_label_weight_mask(0, 1.0, 0.5)
    assert set(np.unique(weights[40:60, 40:60])) == {1.0}
    assert weights[0, 0] == 0.5
