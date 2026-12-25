"""
sampler.py — Balanced batch sampler for hard / normal frames.

Ensures a fixed fraction of hard frames in every batch regardless of the
natural hard / normal imbalance in the dataset.  Hard frames are oversampled
(with replacement) if there are fewer than needed.
"""
from __future__ import annotations
import math
import random
from typing import Iterator, List

from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler):
    """
    Yields indices for one "logical batch" per iteration.

    Each batch contains:
      • ceil(batch_size × hard_ratio)  hard-frame indices (oversampled if needed)
      • batch_size - n_hard            normal-frame indices (sampled without replacement
                                        until exhausted, then reshuffled)

    Args:
        hard_indices   : dataset indices for hard frames.
        normal_indices : dataset indices for normal frames.
        batch_size     : total frames per batch.
        hard_ratio     : target fraction of hard frames per batch.
        num_batches    : total batches per epoch.  Default: enough to see all
                         normal frames at least once.
        seed           : random seed (for reproducibility).
    """

    def __init__(
        self,
        hard_indices: List[int],
        normal_indices: List[int],
        batch_size: int = 32,
        hard_ratio: float = 0.40,
        num_batches: int = -1,
        seed: int = 42,
    ):
        super().__init__()
        if not hard_indices:
            raise ValueError("BalancedBatchSampler: no hard frame indices provided.")
        if not normal_indices:
            raise ValueError("BalancedBatchSampler: no normal frame indices provided.")

        self.hard_indices   = hard_indices
        self.normal_indices = normal_indices
        self.batch_size     = batch_size
        self.n_hard         = max(1, math.ceil(batch_size * hard_ratio))
        self.n_normal       = batch_size - self.n_hard
        self.seed           = seed

        if num_batches < 0:
            # Enough batches to cycle through all normal frames once
            self.num_batches = max(1, math.ceil(len(normal_indices) / self.n_normal))
        else:
            self.num_batches = num_batches

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed)
        normal_pool = list(self.normal_indices)
        rng.shuffle(normal_pool)
        normal_ptr = 0

        for _ in range(self.num_batches):
            # Hard: sample with replacement (oversampling)
            batch_hard = rng.choices(self.hard_indices, k=self.n_hard)

            # Normal: sample without replacement, reshuffle when exhausted
            batch_normal: List[int] = []
            while len(batch_normal) < self.n_normal:
                remaining = self.n_normal - len(batch_normal)
                available = len(normal_pool) - normal_ptr
                if available <= 0:
                    rng.shuffle(normal_pool)
                    normal_ptr = 0
                    available = len(normal_pool)
                take = min(remaining, available)
                batch_normal.extend(normal_pool[normal_ptr: normal_ptr + take])
                normal_ptr += take

            batch = batch_hard + batch_normal
            rng.shuffle(batch)
            yield batch


class FullDatasetSampler(Sampler):
    """
    Yields ONE batch containing ALL dataset indices, shuffled.
    Useful when the dataset is small (≤ 100 frames) and a single batch
    can comfortably fit in GPU memory.
    """

    def __init__(self, num_samples: int, seed: int = 42):
        super().__init__()
        self.num_samples = num_samples
        self.seed        = seed

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[List[int]]:
        indices = list(range(self.num_samples))
        random.Random(self.seed).shuffle(indices)
        yield indices
