"""Multi-dataset batch sampler that keeps every DDP rank on the same dataset at every micro-step.

accelerate shards a batch sampler round-robin: batch i goes to rank i % world_size, and a micro-step consumes
one batch per rank. The stock ProportionalBatchSampler draws the dataset independently per batch, so in one
micro-step the ranks can hold different datasets. Collectives whose shape depends on the dataset then
desync, e.g. GIST's cross-device gather does one all_gather per candidate column, so per-task negative counts
(10 / 5 / 3) hang the job. Emitting each dataset's batches in runs of world_size makes each run one
micro-step on all ranks, with the dataset's own column count everywhere.
"""
from __future__ import annotations

import os
from itertools import accumulate

import torch.distributed as dist
from sentence_transformers.base.sampler import MultiDatasetDefaultBatchSampler
from torch.utils.data import SubsetRandomSampler


def _world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", 1))


class RankSyncedProportionalBatchSampler(MultiDatasetDefaultBatchSampler):
    """Proportional sampling over datasets, in runs of world_size consecutive batches from one dataset.

    Each dataset contributes floor(n_batches / world_size) runs, so at most world_size - 1 batches per
    dataset are dropped per epoch. The run order is a seeded random permutation (seed + epoch); every rank
    builds the same sampler, so every rank sees the same order. The total length is a multiple of
    world_size, so no rank runs out of batches before the others.
    """

    def __init__(self, dataset, batch_samplers, generator=None, seed: int = 0, world_size: int | None = None):
        super().__init__(dataset, batch_samplers=batch_samplers, generator=generator, seed=seed)
        self.world_size = world_size or _world_size()

    def __iter__(self):
        if self.generator and self.seed is not None:
            self.generator.manual_seed(self.seed + self.epoch)
        offsets = [0] + list(accumulate(len(d) for d in self.dataset.datasets))
        runs = [len(s) // self.world_size for s in self.batch_samplers]
        order = SubsetRandomSampler([i for i, r in enumerate(runs) for _ in range(r)], generator=self.generator)
        its = [iter(s) for s in self.batch_samplers]
        for i in order:
            for _ in range(self.world_size):
                yield [j + offsets[i] for j in next(its[i])]

    def __len__(self) -> int:
        return sum(len(s) // self.world_size for s in self.batch_samplers) * self.world_size
