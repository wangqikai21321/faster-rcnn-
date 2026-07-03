import torch

from faster_rcnn.rpn import sample_balanced_positive_negative


def test_sample_balanced_positive_negative():
    torch.manual_seed(0)

    labels = torch.tensor([
        1, 1, 1,
        0, 0, 0, 0,
        -1, -1,
    ])

    positive_mask, negative_mask = sample_balanced_positive_negative(
        labels,
        batch_size=4,
        positive_fraction=0.5,
    )

    assert positive_mask.sum() == 2
    assert negative_mask.sum() == 2

    assert torch.all(labels[positive_mask] == 1)
    assert torch.all(labels[negative_mask] == 0)

    sampled_mask = positive_mask | negative_mask
    assert not torch.any(sampled_mask & (labels == -1))
