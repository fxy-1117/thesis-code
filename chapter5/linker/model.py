from __future__ import annotations


from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer


PairKey = Tuple[int, int]


def legal_choice_log_probabilities(pair_logits: Tensor) -> Tensor:
    """Condition pairwise Ent/Con/Neu logits on the legal 1+2n choices.

    Pair-logit order is Ent, Con, Neu.  Solver-choice order is no-link, then
    Con and Ent for every source paired with the current target.
    """

    if pair_logits.ndim != 2 or pair_logits.shape[1] != 3:
        raise ValueError("pair logits must have shape [pairs, 3]")
    if pair_logits.shape[0] == 0:
        return torch.zeros(1, dtype=pair_logits.dtype, device=pair_logits.device)
    relation_vs_neu = pair_logits[:, :2] - pair_logits[:, 2].unsqueeze(-1)
    choices = torch.cat(
        (
            torch.zeros(
                1, dtype=pair_logits.dtype, device=pair_logits.device
            ),
            relation_vs_neu[:, [1, 0]].reshape(-1),
        )
    )
    return torch.log_softmax(choices, dim=0)


class CrossEncoderTernaryLinker(nn.Module):
    """Jointly encode each ordered source--target atom pair."""

    def __init__(
        self,
        surfaces: Sequence[str],
        pair_keys: Sequence[PairKey],
        *,
        encoder_directory: Path,
        max_length: int = 32,
        tokenization_batch_size: int = 4096,
        classifier_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if int(max_length) <= 0:
            raise ValueError("maximum length must be positive")
        if int(tokenization_batch_size) <= 0:
            raise ValueError("tokenization batch size must be positive")
        if not 0.0 <= float(classifier_dropout) < 1.0:
            raise ValueError("classifier dropout must be in [0, 1)")

        self.surfaces = tuple(str(value) for value in surfaces)
        normalized_keys = [
            (int(source), int(target)) for source, target in pair_keys
        ]
        if len(set(normalized_keys)) != len(normalized_keys):
            raise ValueError("cross-encoder pair vocabulary contains duplicates")
        for source, target in normalized_keys:
            if source not in range(len(self.surfaces)) or target not in range(
                len(self.surfaces)
            ):
                raise ValueError("cross-encoder pair index is out of range")
        self.pair_keys = tuple(normalized_keys)
        self.pair_to_row: Dict[PairKey, int] = {
            key: index for index, key in enumerate(self.pair_keys)
        }
        self.max_length = int(max_length)

        tokenizer = AutoTokenizer.from_pretrained(
            str(encoder_directory), local_files_only=True, use_fast=True
        )
        encoded_chunks: List[Mapping[str, Tensor]] = []
        for start in range(0, len(self.pair_keys), int(tokenization_batch_size)):
            current = self.pair_keys[start : start + int(tokenization_batch_size)]
            encoded_chunks.append(
                tokenizer(
                    [self.surfaces[source] for source, _target in current],
                    [self.surfaces[target] for _source, target in current],
                    add_special_tokens=True,
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
            )
        if encoded_chunks:
            input_ids = torch.cat(
                [chunk["input_ids"] for chunk in encoded_chunks], dim=0
            )
            attention_mask = torch.cat(
                [chunk["attention_mask"] for chunk in encoded_chunks], dim=0
            )
            token_type_ids = (
                torch.cat(
                    [chunk["token_type_ids"] for chunk in encoded_chunks], dim=0
                )
                if all("token_type_ids" in chunk for chunk in encoded_chunks)
                else None
            )
        else:
            input_ids = torch.empty((0, self.max_length), dtype=torch.long)
            attention_mask = torch.empty(
                (0, self.max_length), dtype=torch.long
            )
            token_type_ids = None
        self.register_buffer("pair_input_ids", input_ids, persistent=False)
        self.register_buffer(
            "pair_attention_mask", attention_mask, persistent=False
        )
        self.register_buffer(
            "pair_token_type_ids", token_type_ids, persistent=False
        )

        self.encoder = AutoModel.from_pretrained(
            str(encoder_directory), local_files_only=True
        )
        hidden_size = int(self.encoder.config.hidden_size)
        self.classifier_dropout = nn.Dropout(float(classifier_dropout))
        self.classifier_dense = nn.Linear(hidden_size, hidden_size)
        self.classifier_output = nn.Linear(hidden_size, 3)

    def _pair_logits(self, pair_keys: Sequence[PairKey]) -> Tensor:
        if not pair_keys:
            return torch.empty(
                (0, 3),
                dtype=self.classifier_output.weight.dtype,
                device=self.classifier_output.weight.device,
            )
        try:
            rows = [self.pair_to_row[(int(source), int(target))] for source, target in pair_keys]
        except KeyError as error:
            raise ValueError(f"pair missing from cross-encoder vocabulary: {error}")
        row_tensor = torch.tensor(
            rows, dtype=torch.long, device=self.pair_input_ids.device
        )
        encoder_inputs = {
            "input_ids": self.pair_input_ids.index_select(0, row_tensor),
            "attention_mask": self.pair_attention_mask.index_select(0, row_tensor),
        }
        if self.pair_token_type_ids is not None:
            encoder_inputs["token_type_ids"] = self.pair_token_type_ids.index_select(
                0, row_tensor
            )
        outputs = self.encoder(**encoder_inputs, return_dict=True)
        representation = outputs.last_hidden_state[:, 0, :]
        representation = self.classifier_dropout(representation)
        representation = torch.tanh(self.classifier_dense(representation))
        representation = self.classifier_dropout(representation)
        return self.classifier_output(representation)

    def local_log_probabilities(
        self,
        example_target_specs: Sequence[Sequence[Mapping[str, Any]]],
    ) -> List[List[Tensor]]:
        """Return one legal local distribution for every target atom."""

        flat_specs: List[Mapping[str, Any]] = []
        target_counts: List[int] = []
        pair_keys: List[PairKey] = []
        pair_offsets = [0]
        for specs in example_target_specs:
            current_specs = list(specs)
            target_counts.append(len(current_specs))
            for spec in current_specs:
                flat_specs.append(spec)
                target = int(spec["target_surface_index"])
                pair_keys.extend(
                    (int(source), target)
                    for source in spec["source_surface_indices"]
                )
                pair_offsets.append(len(pair_keys))

        if not flat_specs:
            return [[] for _specs in example_target_specs]
        pair_logits = self._pair_logits(pair_keys)
        flat_local = [
            legal_choice_log_probabilities(
                pair_logits[pair_offsets[index] : pair_offsets[index + 1]]
            )
            for index in range(len(flat_specs))
        ]

        nested: List[List[Tensor]] = []
        cursor = 0
        for count in target_counts:
            nested.append(flat_local[cursor : cursor + count])
            cursor += count
        if cursor != len(flat_local):
            raise AssertionError("target batch split mismatch")
        return nested

    def encoder_parameters(self) -> List[nn.Parameter]:
        return list(self.encoder.parameters())

    def classifier_parameters(self) -> List[nn.Parameter]:
        return [
            *self.classifier_dense.parameters(),
            *self.classifier_output.parameters(),
        ]


from .labels import LABELS


def world_log_probabilities(
    local_log_probabilities: Sequence[Tensor], world_choices: Tensor
) -> Tensor:
    """Return the factorized linker log score of every exact world."""
    if world_choices.ndim != 2:
        raise ValueError("world choices must have shape [worlds, targets]")
    if world_choices.shape[1] != len(local_log_probabilities):
        raise ValueError("world target count disagrees with local scores")
    result = torch.zeros(
        world_choices.shape[0], dtype=torch.float32, device=world_choices.device
    )
    for target_index, local_log in enumerate(local_log_probabilities):
        choices = world_choices[:, target_index]
        if choices.numel() and int(choices.max().item()) >= local_log.numel():
            raise ValueError("world choice exceeds its target's choice space")
        result = result + local_log.index_select(0, choices)
    return result


def trainable_state_dict(model: nn.Module) -> Dict[str, Tensor]:
    names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name in names
    }


def load_trainable_state_dict(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    expected = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(state) != expected:
        raise ValueError("checkpoint keys disagree with trainable linker parameters")
    current = model.state_dict()
    current.update(dict(state))
    model.load_state_dict(current, strict=True)


def single_map_choice_vector(
    local_log_probabilities: Sequence[Tensor],
) -> Tuple[int, ...]:
    """Choose the locally highest-probability legal option for every target."""
    return tuple(int(torch.argmax(value).item()) for value in local_log_probabilities)
