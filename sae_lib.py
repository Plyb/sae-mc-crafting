import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_lib import CraftingCNN

class CaptureOutput(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.outputs = None

    def forward(self, *args):
        outputs = self.inner(*args)
        self.outputs = outputs
        return outputs

def access(obj, path):
    """
    Access a deeply nested property using a path string.
    
    Args:
        obj: The object to traverse
        path: A string path like 'prop.subprop[0].nested'
    
    Returns:
        The value at the specified path
        
    Raises:
        KeyError: If a dictionary key doesn't exist
        IndexError: If a list index is out of range
        AttributeError: If an object attribute doesn't exist
        TypeError: If trying to access properties on non-subscriptable types
    """
    # Parse the path into tokens
    # Split on dots and brackets, keeping the brackets
    tokens = re.findall(r'[^\.\[\]]+', path)
    
    current = obj
    
    for token in tokens:
        # Check if token is a number (array index)
        if token.isdigit():
            current = current[int(token)]
        # Try as dictionary key or list index first
        elif isinstance(current, (dict, list)):
            try:
                # For dictionaries, use string key
                if isinstance(current, dict):
                    current = current[token]
                else:
                    # For lists, try converting to int
                    current = current[int(token)]
            except (KeyError, ValueError, IndexError):
                # If dict key fails or not a valid int, try attribute
                current = getattr(current, token)
        else:
            # For objects, use attribute access
            current = getattr(current, token)
    
    return current

def set_access(obj, path, value):
    """
    Set a deeply nested property using a path string.
    
    Args:
        obj: The object to traverse
        path: A string path like 'prop.subprop[0].nested'
        value: The value to set at the specified path
        
    Raises:
        KeyError: If a dictionary key doesn't exist
        IndexError: If a list index is out of range
        AttributeError: If an object attribute doesn't exist
        TypeError: If trying to access properties on non-subscriptable types
    """
    tokens = re.findall(r'[^\.\[\]]+', path)
    
    if not tokens:
        raise ValueError("Path cannot be empty")
    
    # Navigate to the parent of the target
    current = obj
    for token in tokens[:-1]:
        if token.isdigit():
            current = current[int(token)]
        elif isinstance(current, (dict, list)):
            try:
                if isinstance(current, dict):
                    current = current[token]
                else:
                    current = current[int(token)]
            except (KeyError, ValueError, IndexError):
                current = getattr(current, token)
        else:
            current = getattr(current, token)
    
    # Set the final property
    final_token = tokens[-1]
    if final_token.isdigit():
        current[int(final_token)] = value
    elif isinstance(current, (dict, list)):
        try:
            if isinstance(current, dict):
                current[final_token] = value
            else:
                current[int(final_token)] = value
        except (ValueError, IndexError):
            setattr(current, final_token, value)
    else:
        setattr(current, final_token, value)


def freeze(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = False

class SAE(nn.Module):
    def __init__(self, original_dim: int, expanded_dim: int, sparsity_target: float, sparsity_lambda: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(original_dim, expanded_dim),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(expanded_dim, original_dim),
            nn.Tanh(),
        )
        self.sparsity_target = sparsity_target
        self.sparsity_lambda = sparsity_lambda

        self.loss = 0

    def forward(self, inputs):
        expanded = self.encoder(inputs)
        reconstructed = self.decoder(expanded)

        recon_loss = F.mse_loss(inputs, reconstructed)
        sparsity_loss = self._get_sparsity_loss(expanded)

        self.loss = recon_loss + sparsity_loss

        return reconstructed

    def _get_sparsity_loss(self, expanded):
        rho_hat = torch.mean(expanded, dim=0)
        rho = self.sparsity_target
        eps = 1e-4

        rho_hat = torch.clamp(rho_hat, min=eps, max=1-eps)

        kl_divergence = rho * torch.log(rho / rho_hat) + (1 - rho) *  torch.log((1- rho) / (1 - rho_hat))
        sparsity_loss_raw = torch.sum(kl_divergence)
        return self.sparsity_lambda * sparsity_loss_raw



class CNNWithSAE(nn.Module):
    def __init__(self, inner: CraftingCNN, path: str, expanded_dim: int, sparsity_target: float, sparsity_lambda: float):
        super().__init__()
        target_layer = access(inner, path)
        self.sae = SAE(target_layer.out_features, expanded_dim, sparsity_target, sparsity_lambda).to('cuda')
        freeze(inner)
        set_access(inner, path, nn.Sequential(
            target_layer,
            self.sae,
        ))
        self.inner = inner
        self.tokenizer = self.inner.tokenizer
        self.tags = self.inner.tags

    def forward(self, input, labels = None):
        results_logits, tags_probs, cnn_loss = self.inner(input, labels)
        sae_loss = self.sae.loss

        return results_logits, tags_probs, sae_loss

