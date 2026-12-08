import json
import os
from collections import Counter, OrderedDict

import numpy as np
import torch


FIELD_ORDER = [
    "中线",
    "后牙反牙合或锁牙合",
    "唇倾-上颌",
    "唇倾-下颌",
    "扩弓-上颌",
    "扩弓-下颌",
    "矢状向关系-右",
    "矢状向关系-左",
    "覆牙合",
    "覆盖",
]


_COUNTERFACTUAL_PAIRS = {
    "中线": [("Maintain dental midline", "Improve dental midline")],
    "后牙反牙合或锁牙合": [
        ("Correct posterior crossbite or scissor bite", "Do not correct posterior crossbite")
    ],
    "唇倾-上颌": [
        ("Normal upper incisor inclination", "Upper incisor proclination preferred")
    ],
    "唇倾-下颌": [
        ("Normal lower incisor inclination", "Lower incisor proclination preferred")
    ],
    "扩弓-上颌": [("No maxillary expansion", "Maxillary expansion preferred")],
    "扩弓-下颌": [("No mandibular expansion", "Mandibular expansion preferred")],
    "矢状向关系-右": [
        ("Maintain right molar relationship", "Correct right side to Class I relationship")
    ],
    "矢状向关系-左": [
        ("Maintain left molar relationship", "Correct left side to Class I relationship")
    ],
    "覆牙合": [("Maintain overbite", "Improve overbite")],
    "覆盖": [("Maintain overjet", "Improve overjet")],
}


COUNTERFACTUAL_MAP = {
    field: {value: opposite for pair in pairs for value, opposite in (pair, pair[::-1])}
    for field, pairs in _COUNTERFACTUAL_PAIRS.items()
}


def load_attribute_records(path):
    if not path:
        raise ValueError("attribute_source is required for text variants")
    with open(path, "r", encoding="utf-8") as source_file:
        raw_records = json.load(source_file)
    records = {record["pid"]: record for record in raw_records}
    if len(records) != len(raw_records):
        raise ValueError(f"Duplicate patient IDs in attribute source: {path}")
    return records


def load_id_list(path):
    if not path:
        raise ValueError("text_reference_file is required for random-text")
    with open(path, "r", encoding="utf-8") as id_file:
        return [line.strip() for line in id_file if line.strip()]


def load_attribute_vocab(path):
    if not path:
        raise ValueError("attribute_vocab is required for attribute_embedding")
    with open(path, "r", encoding="utf-8") as vocab_file:
        vocab = json.load(vocab_file)
    if vocab.get("fields") != FIELD_ORDER:
        raise ValueError("attribute_vocab fields do not match the fixed clinical field order")
    category_to_id = {
        (item["field"], item["value"]): int(item["id"])
        for item in vocab["categories"]
    }
    special_tokens = {key: int(value) for key, value in vocab["special_tokens"].items()}
    if "UNK" not in special_tokens or "MASK" not in special_tokens:
        raise ValueError("attribute_vocab must define UNK and MASK special tokens")
    return vocab, category_to_id, special_tokens


def build_attribute_vocab(records, train_ids):
    categories = []
    next_id = 0
    for field_index, field in enumerate(FIELD_ORDER):
        values = sorted({records[patient_id][field] for patient_id in train_ids})
        for value in values:
            categories.append({
                "id": next_id,
                "field_index": field_index,
                "field": field,
                "value": value,
            })
            next_id += 1
    return {
        "version": 1,
        "fields": FIELD_ORDER,
        "categories": categories,
        "special_tokens": {"UNK": next_id, "MASK": next_id + 1},
    }


class ClinicalTextProvider:
    VALID_REPRESENTATIONS = {"pubmedbert", "attribute_embedding", "none"}
    VALID_PERTURBATIONS = {"clean", "shuffled", "random", "masked", "counterfactual"}

    def __init__(self, indexes, config):
        self.indexes = list(indexes)
        self.text_feature_path = config.text_feature_path
        self.attribute_source = getattr(config, "attribute_source", None)
        self.text_reference_file = getattr(config, "text_reference_file", None)
        self.representation = str(getattr(config, "text_representation", "pubmedbert"))
        self.perturbation = str(getattr(config, "text_perturbation", "clean"))
        self.seed = int(getattr(config, "text_perturbation_seed", 42))
        self.cache_enabled = bool(getattr(config, "cache_text_feature", True))
        self.cache_size = max(0, int(getattr(config, "text_cache_size", 256)))
        self._embedding_cache = OrderedDict()

        if self.representation not in self.VALID_REPRESENTATIONS:
            raise ValueError(f"Unknown text_representation: {self.representation}")
        if self.perturbation not in self.VALID_PERTURBATIONS:
            raise ValueError(f"Unknown text_perturbation: {self.perturbation}")
        if self.representation == "none" and self.perturbation != "clean":
            raise ValueError(
                "Text perturbations require a text-bearing representation; "
                f"got {self.representation}/{self.perturbation}"
            )

        needs_attributes = self.representation == "attribute_embedding" or self.perturbation in {
            "random", "counterfactual"
        }
        self.records = (
            load_attribute_records(self.attribute_source)
            if needs_attributes else None
        )
        if self.records is not None:
            missing = sorted(set(self.indexes) - set(self.records))
            if missing:
                raise ValueError(f"Missing clinical attributes for {len(missing)} samples: {missing[:5]}")

        self.vocab = None
        self.category_to_id = None
        self.special_tokens = None
        if self.representation == "attribute_embedding":
            self.vocab, self.category_to_id, self.special_tokens = load_attribute_vocab(
                getattr(config, "attribute_vocab", None)
            )

        self.reference_ids = []
        self._canonical_sources = {}
        if self.perturbation in {"random", "counterfactual"}:
            self.reference_ids = load_id_list(self.text_reference_file)
            missing_reference = sorted(set(self.reference_ids) - set(self.records))
            if missing_reference:
                raise ValueError(
                    f"Missing reference attributes for {len(missing_reference)} samples: "
                    f"{missing_reference[:5]}"
                )
            for patient_id in self.reference_ids:
                record = self.records[patient_id]
                for field_index, field in enumerate(FIELD_ORDER):
                    self._canonical_sources.setdefault(
                        (field, record[field]), (patient_id, field_index)
                    )

        self.shuffle_sources = self._build_derangement() if self.perturbation == "shuffled" else {}
        self.random_values = self._build_random_values() if self.perturbation == "random" else {}
        self.counterfactual_values, self.flip_counts = (
            self._build_counterfactual_values()
            if self.perturbation == "counterfactual" else ({}, {})
        )

    def _load_embedding(self, patient_id):
        if self.cache_enabled and patient_id in self._embedding_cache:
            self._embedding_cache.move_to_end(patient_id)
            return self._embedding_cache[patient_id]
        path = os.path.join(self.text_feature_path, f"{patient_id}.pt")
        text_feature = torch.load(path, map_location="cpu")
        if torch.is_tensor(text_feature):
            text_feature = text_feature.detach().cpu().numpy()
        text_feature = np.asarray(text_feature, dtype=np.float32)
        if text_feature.shape != (len(FIELD_ORDER), 768):
            raise ValueError(
                f"Expected PubMedBERT feature [10, 768] for {patient_id}, got {text_feature.shape}"
            )
        if self.cache_enabled and self.cache_size > 0:
            self._embedding_cache[patient_id] = text_feature
            self._embedding_cache.move_to_end(patient_id)
            while len(self._embedding_cache) > self.cache_size:
                self._embedding_cache.popitem(last=False)
        return text_feature

    def _build_derangement(self):
        if len(self.indexes) < 2:
            raise ValueError("shuffled-text requires at least two samples")
        rng = np.random.RandomState(self.seed)
        cycle = rng.permutation(len(self.indexes))
        source_positions = np.empty_like(cycle)
        source_positions[cycle] = np.roll(cycle, -1)
        mapping = {
            patient_id: self.indexes[int(source_positions[position])]
            for position, patient_id in enumerate(self.indexes)
        }
        if any(target == source for target, source in mapping.items()):
            raise AssertionError("Derangement unexpectedly contains a self mapping")
        return mapping

    def _build_random_values(self):
        rng = np.random.RandomState(self.seed)
        field_values = {
            field: [self.records[patient_id][field] for patient_id in self.reference_ids]
            for field in FIELD_ORDER
        }
        return {
            patient_id: {
                field: field_values[field][rng.randint(len(field_values[field]))]
                for field in FIELD_ORDER
            }
            for patient_id in self.indexes
        }

    def _build_counterfactual_values(self):
        values_by_patient = {}
        flip_counts = {}
        for patient_id in self.indexes:
            record = self.records[patient_id]
            values = {}
            count = 0
            for field in FIELD_ORDER:
                original = record[field]
                replacement = COUNTERFACTUAL_MAP[field].get(original, original)
                values[field] = replacement
                count += int(replacement != original)
            values_by_patient[patient_id] = values
            flip_counts[patient_id] = count
        return values_by_patient, flip_counts

    def _embedding_for_value(self, field, value):
        source = self._canonical_sources.get((field, value))
        if source is None:
            raise ValueError(f"No train-reference PubMedBERT feature for {field}={value!r}")
        patient_id, field_index = source
        return self._load_embedding(patient_id)[field_index]

    def get(self, patient_id):
        if self.representation == "none":
            return np.zeros((len(FIELD_ORDER), 768), dtype=np.float32)
        if self.representation == "attribute_embedding":
            if self.perturbation == "masked":
                return np.full(
                    len(FIELD_ORDER),
                    self.special_tokens["MASK"],
                    dtype=np.int64,
                )
            if self.perturbation == "shuffled":
                record = self.records[self.shuffle_sources[patient_id]]
            elif self.perturbation == "random":
                record = self.random_values[patient_id]
            elif self.perturbation == "counterfactual":
                record = self.counterfactual_values[patient_id]
            else:
                record = self.records[patient_id]
            unknown_id = self.special_tokens["UNK"]
            return np.asarray([
                self.category_to_id.get((field, record[field]), unknown_id)
                for field in FIELD_ORDER
            ], dtype=np.int64)

        if self.perturbation == "clean":
            return self._load_embedding(patient_id).copy()
        if self.perturbation == "shuffled":
            return self._load_embedding(self.shuffle_sources[patient_id]).copy()
        if self.perturbation == "masked":
            return np.zeros((len(FIELD_ORDER), 768), dtype=np.float32)

        values = (
            self.random_values[patient_id]
            if self.perturbation == "random" else self.counterfactual_values[patient_id]
        )
        return np.stack([
            self._embedding_for_value(field, values[field])
            for field in FIELD_ORDER
        ]).astype(np.float32, copy=False)

    def metadata(self):
        metadata = {
            "text_representation": self.representation,
            "text_perturbation": self.perturbation,
            "text_perturbation_seed": self.seed,
            "num_samples": len(self.indexes),
        }
        if self.perturbation == "shuffled":
            metadata["self_mappings"] = sum(
                target == source for target, source in self.shuffle_sources.items()
            )
            metadata["sample_mapping"] = self.shuffle_sources
        elif self.perturbation == "random":
            metadata["reference_sample_count"] = len(self.reference_ids)
            metadata["reference_file"] = self.text_reference_file
            metadata["attribute_source"] = self.attribute_source
            metadata["reference_field_counts"] = {
                field: dict(Counter(self.records[patient_id][field] for patient_id in self.reference_ids))
                for field in FIELD_ORDER
            }
            metadata["field_counts"] = {
                field: dict(Counter(values[field] for values in self.random_values.values()))
                for field in FIELD_ORDER
            }
            metadata["sample_assignments"] = self.random_values
        elif self.perturbation == "counterfactual":
            field_flip_counts = {
                field: sum(
                    self.records[patient_id][field]
                    != self.counterfactual_values[patient_id][field]
                    for patient_id in self.indexes
                )
                for field in FIELD_ORDER
            }
            metadata.update({
                "cases_with_flip": sum(count > 0 for count in self.flip_counts.values()),
                "total_flips": sum(self.flip_counts.values()),
                "mean_flips_per_case": float(np.mean(list(self.flip_counts.values()))),
                "min_flips_per_case": min(self.flip_counts.values()),
                "max_flips_per_case": max(self.flip_counts.values()),
                "field_flip_counts": field_flip_counts,
                "field_flip_rates": {
                    field: float(count / len(self.indexes))
                    for field, count in field_flip_counts.items()
                },
                "sample_flip_counts": self.flip_counts,
                "counterfactual_map": COUNTERFACTUAL_MAP,
                "reference_file": self.text_reference_file,
                "attribute_source": self.attribute_source,
            })
        elif self.representation == "attribute_embedding":
            metadata.update({
                "num_categories": len(self.vocab["categories"]),
                "special_tokens": self.special_tokens,
            })
        return metadata
