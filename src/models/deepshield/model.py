"""Approved ResMLP architecture for DeepShield intrusion detection."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two-layer residual block with BatchNorm, ReLU, Dropout, and identity skip.

    Computes ``y = ReLU(F(x) + x)``, preserving the feature dimension ``dim``.
    """

    def __init__(self, dim: int = 256, dropout: float = 0.10) -> None:
        """Initialize a residual block.

        Args:
            dim: Input and output feature dimension for the block.
            dropout: Dropout probability applied after the first activation.
        """
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.main_path = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual transformation to a batch of hidden vectors."""
        return self.activation(self.main_path(x) + x)


class ResMLP(nn.Module):
    """Residual Multi-Layer Perceptron for tabular network intrusion detection.

    Returns raw class logits suitable for ``nn.CrossEntropyLoss``.
    """

    def __init__(
        self,
        input_dim: int = 65,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        head_dim: int = 128,
        num_classes: int = 15,
        block_dropout: float = 0.10,
        head_dropout: float = 0.20,
    ) -> None:
        """Initialize the ResMLP architecture.

        Args:
            input_dim: Number of input features.
            hidden_dim: Hidden width across the projection and residual blocks.
            num_blocks: Number of stacked residual blocks.
            head_dim: Hidden dimension of the classification head.
            num_classes: Number of output classes (logits).
            block_dropout: Dropout probability inside each residual block.
            head_dropout: Dropout probability in the classification head.
        """
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or head_dim <= 0 or num_classes <= 0:
            raise ValueError("All layer dimensions must be positive integers.")
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be non-negative, got {num_blocks}.")
        if not 0.0 <= head_dropout < 1.0:
            raise ValueError(
                f"head_dropout must be in [0.0, 1.0), got {head_dropout}."
            )

        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.residual_blocks = nn.Sequential(
            *[
                ResidualBlock(dim=hidden_dim, dropout=block_dropout)
                for _ in range(num_blocks)
            ]
        )
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits for input batch ``(batch_size, input_dim)``."""
        hidden = self.input_projection(x)
        hidden = self.residual_blocks(hidden)
        return self.classification_head(hidden)
