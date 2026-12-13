from __future__ import annotations

import random
from collections import Counter, OrderedDict
from typing import Iterable, List, Optional, Sequence

import torch
from torch.utils.data import Sampler


class GroupCoherentBatchSampler(Sampler[List[int]]):
    """Batch sampler that never splits one group across multiple batches.

    `batch_size` is interpreted as the maximum number of member rows in a batch.
    Groups are packed whole; if a single group exceeds `batch_size`, it is emitted
    as a single oversize batch to preserve semantics.
    """

    def __init__(
        self,
        group_ids: Sequence[str],
        *,
        batch_size: int,
        shuffle: bool,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got: {batch_size}")
        self.group_ids = [str(g) for g in group_ids]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._iter_count = 0

        grouped: "OrderedDict[str, List[int]]" = OrderedDict()
        for idx, group_id in enumerate(self.group_ids):
            grouped.setdefault(group_id, []).append(int(idx))
        self._group_to_indices = grouped
        self._group_order = list(grouped.keys())

    def __len__(self) -> int:
        if not self._group_order:
            return 0
        count = 0
        running = 0
        for group_id in self._group_order:
            size = len(self._group_to_indices[group_id])
            if running and running + size > self.batch_size:
                count += 1
                running = 0
            running += size
            if running >= self.batch_size:
                count += 1
                running = 0
        if running and not self.drop_last:
            count += 1
        return count

    def __iter__(self) -> Iterable[List[int]]:
        group_order = list(self._group_order)
        if self.shuffle:
            rng = random.Random(self.seed + self._iter_count)
            rng.shuffle(group_order)
        self._iter_count += 1

        batch: List[int] = []
        batch_size = 0
        for group_id in group_order:
            member_indices = self._group_to_indices[group_id]
            group_size = len(member_indices)
            if batch and batch_size + group_size > self.batch_size:
                yield batch
                batch = []
                batch_size = 0
            if group_size > self.batch_size:
                if batch:
                    yield batch
                    batch = []
                    batch_size = 0
                yield list(member_indices)
                continue
            batch.extend(member_indices)
            batch_size += group_size
        if batch and not self.drop_last:
            yield batch


class WeightedGroupBatchSampler(Sampler[List[int]]):
    """Group-coherent sampler with weighted group-level resampling.

    Sampling happens in units of groups. When a group is drawn, all of its member rows
    are emitted together. `batch_size` is interpreted as the maximum number of member
    rows in one batch; groups are never split to satisfy the limit.
    """

    def __init__(
        self,
        group_ids: Sequence[str],
        *,
        group_weights: Sequence[float],
        batch_size: int,
        replacement: bool,
        groups_per_epoch: int,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got: {batch_size}")
        if groups_per_epoch <= 0:
            raise ValueError(f"groups_per_epoch must be positive, got: {groups_per_epoch}")

        self.group_ids = [str(g) for g in group_ids]
        self.batch_size = int(batch_size)
        self.replacement = bool(replacement)
        self.groups_per_epoch = int(groups_per_epoch)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._iter_count = 0

        grouped: "OrderedDict[str, List[int]]" = OrderedDict()
        for idx, group_id in enumerate(self.group_ids):
            grouped.setdefault(group_id, []).append(int(idx))
        self._group_to_indices = grouped
        self._group_order = list(grouped.keys())

        weights_tensor = torch.as_tensor(list(group_weights), dtype=torch.double)
        if weights_tensor.ndim != 1 or weights_tensor.numel() != len(self._group_order):
            raise ValueError(
                "group_weights must align with unique group order; "
                f"expected {len(self._group_order)} entries, got {int(weights_tensor.numel())}"
            )
        if bool((weights_tensor < 0).any().item()):
            raise ValueError("group_weights must be non-negative")
        positive = weights_tensor > 0
        if not bool(positive.any().item()):
            raise ValueError("group_weights must contain at least one positive entry")
        if not self.replacement and int(positive.sum().item()) < self.groups_per_epoch:
            self.groups_per_epoch = int(positive.sum().item())
        self._group_weights = weights_tensor

    def _sample_group_order(self, *, iteration: int) -> List[str]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + int(iteration))
        sampled_indices = torch.multinomial(
            self._group_weights,
            num_samples=self.groups_per_epoch,
            replacement=self.replacement,
            generator=generator,
        ).tolist()
        return [self._group_order[int(idx)] for idx in sampled_indices]

    def _pack_group_order(self, group_order: Sequence[str]) -> List[List[int]]:
        batches: List[List[int]] = []
        batch: List[int] = []
        batch_size = 0
        batch_groups = set()
        for group_id in group_order:
            member_indices = self._group_to_indices[group_id]
            group_size = len(member_indices)
            if batch and (batch_size + group_size > self.batch_size or group_id in batch_groups):
                batches.append(batch)
                batch = []
                batch_size = 0
                batch_groups = set()
            if group_size > self.batch_size:
                if batch:
                    batches.append(batch)
                    batch = []
                    batch_size = 0
                    batch_groups = set()
                batches.append(list(member_indices))
                continue
            batch.extend(member_indices)
            batch_size += group_size
            batch_groups.add(group_id)
        if batch and not self.drop_last:
            batches.append(batch)
        return batches

    def __len__(self) -> int:
        return len(self._pack_group_order(self._sample_group_order(iteration=self._iter_count)))

    def __iter__(self) -> Iterable[List[int]]:
        group_order = self._sample_group_order(iteration=self._iter_count)
        self._iter_count += 1
        for batch in self._pack_group_order(group_order):
            yield batch


def validate_group_complete_batch(
    group_ids: Sequence[object],
    group_sizes: Sequence[object],
) -> None:
    """Raise if a batch contains only a subset of a group's members."""

    group_ids_norm = [str(group_id) for group_id in group_ids]
    observed = Counter(group_ids_norm)
    expected = {}
    for group_id, group_size in zip(group_ids_norm, group_sizes, strict=False):
        expected.setdefault(group_id, int(group_size))
    incomplete = [
        {
            "group_id": group_id,
            "seen_in_batch": int(observed[group_id]),
            "expected_group_size": int(expected[group_id]),
        }
        for group_id in observed
        if int(expected[group_id]) != int(observed[group_id])
    ]
    if incomplete:
        preview = ", ".join(
            f"{item['group_id']}({item['seen_in_batch']}/{item['expected_group_size']})"
            for item in incomplete[:5]
        )
        raise ValueError(
            "Incomplete group batch detected for base(group)+sample-final path. "
            f"Groups must stay intact within one batch, examples: {preview}"
        )
