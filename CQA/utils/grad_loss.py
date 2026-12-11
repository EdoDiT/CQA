from contextlib import nullcontext
from typing import Callable, Optional, Sequence
import torch
import torch.nn as nn

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def _math_sdpa_context():
        return sdpa_kernel([SDPBackend.MATH])
except ImportError:
    def _math_sdpa_context():
        if torch.cuda.is_available() and hasattr(torch.backends.cuda, "sdp_kernel"):
            return torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_math=True, enable_mem_efficient=False
            )
        return nullcontext()


def compute_input_gradients(
    images: torch.Tensor,
    backbone: Callable[[torch.Tensor], torch.Tensor],
    proj_layer: nn.Module,
    concept_indices: Sequence[int],
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute input gradients d(c_k(x)) / dx for selected concepts.
        B: batch size, C: num channels, H: height, W: width, D: feature dim, K: num concepts, S: num selected concepts.
    Args:
        images: Batch of preprocessed input images, shape (B, C, H, W).
        backbone: Frozen feature extractor mapping (B, C, H, W) -> (B, D).
        proj_layer: Trainable concept projection layer mapping (B, D) -> (B, K).
        concept_indices: Concept indices k to compute gradients for (length S).
        create_graph: Keep autograd graph so loss.backward() updates proj_layer.

    Returns:
        Tensor of input gradients with shape (B, S, C, H, W),
        where S = len(concept_indices).
    """
    grad_images = images.detach().requires_grad_(True) # [B, C, H, W]
    # Force math SDPA kernel so double-backward (create_graph=True) works through
    # CLIP's AttentionPool2d / MultiheadAttention (fused efficient/flash kernels lack 2nd derivatives).
    with _math_sdpa_context():
        features = backbone(grad_images) # [B, D] if clip, [B, D, 1, 1] if convnet
        concept_activations_scores = proj_layer(features.flatten(1)) # [B, K]
        grad_concept_maps = []
        last_idx = len(concept_indices) - 1
        for idx, k in enumerate(concept_indices):
            grad_k_concept_map = torch.autograd.grad(
                outputs=concept_activations_scores[:, k].sum(), # [B, K] -> scalar
                inputs=grad_images,
                create_graph=create_graph,
                retain_graph=create_graph or (idx < last_idx),
            )[0] # [B, C, H, W]
            grad_concept_maps.append(grad_k_concept_map)

    return torch.stack(grad_concept_maps, dim=1)


def compute_gradient_overlap(
    grads: torch.Tensor,
    positive_only: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute mean pairwise cosine similarity between concept gradient maps.

    Args:
        grads: Input gradients for S concepts, shape (B, S, C, H, W).
        positive_only: If True, zero out negative gradient values (ReLU) before
            measuring overlap (only penalize overlapping positive evidence).
        eps: Small constant for numerical stability when normalizing.

    Returns:
        Scalar tensor: mean overlap across the batch and all concept pairs (k < l).
    """
    if positive_only:
        grads = torch.relu(grads)
    grads = grads.flatten(2)  # (B, S, C, H, W) -> (B, S, C*H*W)
    norms = (grads.pow(2).sum(dim=2, keepdim=True) + eps).sqrt()
    grads = grads / norms
    cos_sim_matrix = grads @ grads.transpose(1, 2)  # (B, S, S)
    size = cos_sim_matrix.shape[1]
    mask = torch.triu(torch.ones(size, size, dtype=torch.bool, device=cos_sim_matrix.device), diagonal=1)
    return cos_sim_matrix[:, mask].mean()


def grad_decorrelation_loss(
    images: torch.Tensor,
    backbone: Callable[[torch.Tensor], torch.Tensor],
    proj_layer: nn.Module,
    grad_lambda: float,
    num_concepts_sample: Optional[int] = None,
    positive_only: bool = True,
    eps: float = 1e-8,
    create_graph: bool = True
) -> torch.Tensor:
    """Compute weighted input-gradient decorrelation loss term.

    Returns 0 if grad_lambda <= 0.

    Args:
        images: Batch of preprocessed input images, shape (B, C, H, W).
        backbone: Frozen feature extractor mapping (B, C, H, W) -> (B, D).
        proj_layer: Trainable concept projection layer mapping (B, D) -> (B, K).
        grad_lambda: Weight multiplying the gradient overlap loss.
        num_concepts_sample: Number of concepts to randomly sample per batch
            (None = use all K concepts).
        positive_only: Passed to compute_gradient_overlap.
        eps: Passed to compute_gradient_overlap.

    Returns:
        Scalar tensor: grad_lambda * overlap (or 0.0 on images.device if disabled).
    """
    # If grad_lambda <= 0, this loss term is disabled
    if grad_lambda <= 0:
        return torch.tensor(0.0, device=images.device)
    # If specified, only compute gradients for a random subset of concepts (to save memory)
    if num_concepts_sample is None:
        concept_indices = list(range(proj_layer.out_features))
    else:
        concept_indices = torch.randperm(proj_layer.out_features)[:num_concepts_sample].tolist()
    grads = compute_input_gradients(
        images=images,
        backbone=backbone,
        proj_layer=proj_layer,
        concept_indices=concept_indices,
        create_graph=create_graph
    )
    overlap = compute_gradient_overlap(
        grads=grads,
        positive_only=positive_only,
        eps=eps
    )
    return grad_lambda * overlap
