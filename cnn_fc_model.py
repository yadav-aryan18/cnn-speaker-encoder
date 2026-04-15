"""CNN-based speaker encoder for fixed-width mel-spectrogram chunks."""

import torch
import torch.nn as nn


#CNN Model Pipeline
class CNN_speaker_encoder(nn.Module):
    """
    Map a mel-spectrogram chunk to a fixed-dimensional speaker embedding.

    The convolution stack extracts local time-frequency patterns from a chunk with shape
    `(1, F, T)`, global average pooling removes the remaining spatial dimensions, and
    the final linear layer places the pooled statistics into the speaker embedding space.
    """

    def __init__(self, embedding_size=256):
        """
        Construct the convolution stack and linear projection head.

        Args:
            embedding_size: Dimensionality of the speaker embedding emitted by `forward`.
        """
        super().__init__()
        self.network = nn.Sequential(
        # Conv layer 1 where Input Shape is (1, 80, 154) and Output Shape is (32, 80, 154)
        nn.Conv2d(
                in_channels=1, out_channels=32, kernel_size=5,
                stride=1, padding=2, padding_mode='zeros'
                ), 

        nn.BatchNorm2d(num_features=32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

        # Conv layer 2
        nn.Conv2d(
                in_channels=32, out_channels=64, kernel_size=(5, 5),
                stride=(1, 1), padding=(2, 2), padding_mode='zeros'
                ),

        nn.BatchNorm2d(num_features=64),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

        # Conv layer 3
        nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(5, 5),
                                stride=(1, 1), padding=(2, 2), padding_mode='zeros'
                                ),

        nn.BatchNorm2d(num_features=128),
        nn.ReLU(),

        # Conv layer 4
        nn.Conv2d(
                in_channels=128, out_channels=128, kernel_size=(5, 5),
                stride=(1, 1), padding=(2, 2), padding_mode='zeros'
                )
        )

        # Global Average Pooling over (F, T) to output (B, C, 1, 1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Linear Layer for projection
        self.fc = nn.Linear(128, embedding_size)



    def forward(self, x, lengths=None):
        """
        Encode each chunk and project it onto the unit L2 sphere.

        Args:
            x: Batch of mel chunks with shape `(B, 1, F, T)`.
            lengths: Unused placeholder kept for interface compatibility.

        Returns:
            Tensor of shape `(B, embedding_size)` where each row has Euclidean norm 1.

        Notes:
            `torch.nn.functional.normalize(x, p=2, dim=1)` divides every embedding
            vector by its L2 norm, `sqrt(sum_j x_j^2)`. This keeps speaker identity in
            the direction of the vector rather than its magnitude, which matches GE2E-
            style training and makes cosine similarity equivalent to a dot product
            between unit vectors.
        """

        x = self.network(x)         # (B, C, F, T)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)              # (B, embedding_size)

        x = torch.nn.functional.normalize(x, p=2, dim=1)  # L2 normalization (for GE2E)

        return x



