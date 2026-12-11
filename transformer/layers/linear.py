"""Part 1 - Linear layer (generalizes nn_lab Model.syns / Model.biass).

See docs/plan.md §3.
"""
import numpy as np
from typing import Callable
from nn_lab.NN_Helpers import glorot_uniform
from transformer.layers.module import Module


class Linear(Module):
    """Affine map y = x W + b over the last axis."""

    # Linear = ONE lab layer, without the activation.
    #   lab:   temp = temp @ self.syns[i] + self.biass[i]
    #   here:  y    = x    @ self.W       + self.b

    def __init__(self, in_features: int, out_features: int,
                 initializer: Callable = glorot_uniform, bias: bool = True) -> None:
        super().__init__()
        self.inn = in_features
        self.outn = out_features
        self.W = initializer(in_features,out_features)
        self.is_bias = bias
        self.b = np.zeros(out_features) if bias else None
        self.dW = np.zeros((in_features,out_features))
        self.db = np.zeros(out_features)
        self.param_names = ["W", "b"] if bias else ["W"]   # tells Module what to train

    def forward(self, x: np.ndarray) -> np.ndarray:
        """(..., in_features) -> (..., out_features)."""
        self.x = x    
        return x @ self.W + (self.b if self.is_bias else np.zeros(self.outn))  

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """(..., out_features) -> (..., in_features); stores dW, db."""
        
        x = self.x.reshape(-1,self.inn)
        dout_ = dout.reshape(-1,self.outn)
            
        self.dW += x.T @ dout_
        self.db += dout_.sum(0)
        return dout @ self.W.T
