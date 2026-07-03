import torch


def sample_balanced_positive_negative(
    labels,
    batch_size=256,
    positive_fraction=0.5,
):
    """鎸夊浐瀹氭瘮渚嬮噰鏍锋璐熸牱鏈€?
    labels: [N]锛?=positive锛?=negative锛?1=ignore
    return:
        positive_mask: [N] bool tensor
        negative_mask: [N] bool tensor
    """
    positive_indices = torch.where(labels == 1)[0]
    negative_indices = torch.where(labels == 0)[0]

    num_positive = min(
        positive_indices.numel(),
        int(batch_size * positive_fraction),
    )
    num_negative = min(
        negative_indices.numel(),
        batch_size - num_positive,
    )

    permuted_positive = torch.randperm(
        positive_indices.numel(),
        device=labels.device,
    )[:num_positive]
    permuted_negative = torch.randperm(
        negative_indices.numel(),
        device=labels.device,
    )[:num_negative]

    sampled_positive_indices = positive_indices[permuted_positive]
    sampled_negative_indices = negative_indices[permuted_negative]

    positive_mask = torch.zeros_like(labels, dtype=torch.bool)
    negative_mask = torch.zeros_like(labels, dtype=torch.bool)

    positive_mask[sampled_positive_indices] = True
    negative_mask[sampled_negative_indices] = True

    return positive_mask, negative_mask
