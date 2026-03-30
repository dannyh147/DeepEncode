import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, embedding_dim, embedding_class_num, commitment_penalty): 
        super(VectorQuantizer, self).__init__()
        self._embedding_dim = embedding_dim
        self._embedding_class_num = embedding_class_num
        self._commitment_penalty = commitment_penalty

        self._embedding = nn.Embedding(self._embedding_class_num, self._embedding_dim) #this is the codebook for the vector quantizer
        self._embedding.weight.data.uniform_(-1 / self._embedding_class_num, 1 / self._embedding_class_num) #initialize the codebook with random uniform distribution
        
        
    def forward(self, inputs):
        #inputs (B, D, H, W) to (B, H, W, D) for flattening
        #b is the number of images in the batch for the vector quantizer
        inputs  = inputs.permute(0, 2, 3, 1).contiguous() # (B, H, W, D)
        input_shape = inputs.shape
        
        flat_inputs = inputs.view(-1, self._embedding_dim) # (B*H*W, D) -> flatten the input for vector quantization
        
        distances = (torch.sum(flat_inputs**2, dim=1, keepdim=True) #||x-y||^2 = ||x||^2 + ||y||^2 - 2*xTy
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_inputs, self._embedding.weight.t())) # (B*H*W, embedding_class_num) -> calculate the distance between the input and the codebook embeddings
        #embedding.weight is the y in the equation because it acts as the cookbook's embeddings
        
        closest_vector_idx = torch.argmin(distances, dim=1) # (B*H*W,) -> get the indices of the closest vector in the codebook
        encoding = torch.zeros(closest_vector_idx.shape[0], self._embedding_class_num, device=inputs.device) # (B*H*W, embedding_class_num) -> create a placeholder for the encoding
        encoding.scatter_(1, closest_vector_idx.unsqueeze(1), 1) # one-hot encode the closest vector indices
        
        #quantize the inputs
        quantized = torch.matmul(encoding, self._embedding.weight).view(input_shape) #multiplies the one-hot encoding with the codebook to get the quantized vectors, then reshape back to (B, H, W, D)

        e_latent_loss = F.mse_loss(quantized.detach(), inputs) #commitment loss = ||sg[quantized] - inputs||^2, where sg is the stop gradient operator that prevents gradients from flowing back to the quantized vectors
        q_latent_loss = F.mse_loss(quantized, inputs.detach()) #codebook loss = ||quantized - sg[inputs]||^2, where sg is the stop gradient operator that prevents gradients from flowing back to the inputs
        loss = q_latent_loss + self._commitment_penalty * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach() #straight-through estimator: quantized + (quantized - inputs).detach() allows gradients to flow through the quantized vectors during backpropagation
        
        return quantized.permute(0, 3, 1, 2).contiguous(), loss, closest_vector_idx # (B, D, H, W) -> permute back to the original shape and return the quantized vectors and the loss
        
        
        
        
        
        
        
        