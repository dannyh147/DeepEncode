import torch
import torch.nn as nn
import torch.nn.functional as F

from vector_quantizer import VectorQuantizer
from encoder_decoder import Encoder, Decoder

class VQVAE(nn.Module):
    def __init__(self, in_channels=3, num_hiddens=128, embedding_dim=64, num_embeddings=512, commitment_cost=0.25):
        super(VQVAE, self).__init__()
        
        self.encoder = Encoder(in_channels, num_hiddens, 2, 32)
        # Pre-quantization convolution to match embedding dimensions
        self.pre_vq_conv = nn.Conv2d(num_hiddens, embedding_dim, kernel_size=1, stride=1)
        
        self.vq = VectorQuantizer(embedding_dim, num_embeddings, commitment_cost)
        self.decoder = Decoder(embedding_dim, num_hiddens, in_channels)

    def forward(self, x):
        # 1. Dimensionality Reduction
        z = self.encoder(x)
        z = self.pre_vq_conv(z)

        # 2. Learned Quantization
        quantized, vq_loss, _ = self.vq(z)

        # 3. Reconstruction
        x_recon = self.decoder(quantized)

        return x_recon, vq_loss