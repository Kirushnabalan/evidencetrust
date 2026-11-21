import numpy as np

from evidencetrust.semantic.model import CLS_ID, PAD_ID, SEP_ID, best_f1_threshold, eval_metrics, pad_batch


def test_pad_batch_frames_cls_sep_and_pads():
    ids, mask = pad_batch([[10, 11, 12], [20]], max_tokens=2)
    # first sequence truncated to max_tokens=2 -> [CLS, 10, 11, SEP]
    assert ids.shape == (2, 4)
    assert list(ids[0]) == [CLS_ID, 10, 11, SEP_ID]
    assert list(mask[0]) == [1, 1, 1, 1]
    # second sequence padded -> [CLS, 20, SEP, PAD]
    assert list(ids[1]) == [CLS_ID, 20, SEP_ID, PAD_ID]
    assert list(mask[1]) == [1, 1, 1, 0]


def test_eval_metrics_splits_truncated_vs_non_truncated():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.85, 0.9, 0.15, 0.3, 0.2, 0.25])
    trunc = np.array([False, False, False, False, True, True, True, True])
    res = eval_metrics(y, p, truncated=trunc, threshold=0.5)
    assert {"threshold", "all", "non_truncated", "truncated"} <= set(res.keys())
    # Non-truncated vulnerable samples (0.85, 0.9) are caught at 0.5; truncated ones (0.3, 0.25) are missed
    assert res["non_truncated"]["recall"] == 1.0
    assert res["truncated"]["recall"] == 0.0
    assert 0.05 <= best_f1_threshold(y, p) <= 0.90
