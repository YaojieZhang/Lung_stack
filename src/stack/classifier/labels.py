"""Response-label mappings for Stack classifier experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class LabelMapping:
    """Describe how original response labels map to classifier targets."""

    mode: str
    output_labels: tuple[str, ...]
    original_to_output: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return asdict(self)


THREE_CLASS_MAPPING = LabelMapping(
    mode="three_class",
    output_labels=("NMPR", "MPR", "pCR"),
    original_to_output={"NMPR": "NMPR", "MPR": "MPR", "pCR": "pCR"},
)

NONRESPONDER_VS_RESPONDER_MAPPING = LabelMapping(
    mode="nonresponder_vs_responder",
    output_labels=("Non-Responder", "Responder"),
    original_to_output={
        "NMPR": "Non-Responder",
        "MPR": "Responder",
        "pCR": "Responder",
    },
)

_MAPPINGS = {
    THREE_CLASS_MAPPING.mode: THREE_CLASS_MAPPING,
    NONRESPONDER_VS_RESPONDER_MAPPING.mode: NONRESPONDER_VS_RESPONDER_MAPPING,
}


def get_label_mapping(mode: str) -> LabelMapping:
    """Return the configured label mapping or raise for an unknown mode."""

    normalized = str(mode).strip()
    if normalized == "non_responder_vs_responder":
        normalized = "nonresponder_vs_responder"
    try:
        return _MAPPINGS[normalized]
    except KeyError as exc:
        raise ValueError(
            f"Unknown label mode {mode!r}; expected one of {tuple(_MAPPINGS)}"
        ) from exc


def transform_sample_labels(
    sample_labels: Mapping[str, str],
    mapping: LabelMapping,
) -> dict[str, str]:
    """Map patient labels without mutating the original mapping."""

    transformed: dict[str, str] = {}
    for sample_id, original_label in sample_labels.items():
        try:
            transformed[str(sample_id)] = mapping.original_to_output[str(original_label)]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported original label {original_label!r} for sample_id {sample_id}; "
                f"expected {tuple(mapping.original_to_output)}"
            ) from exc
    return transformed


def build_target_record(
    *,
    sample_id: str,
    original_response: str,
    mapping: LabelMapping,
) -> dict[str, object]:
    """Build the label fields stored with predictions and dataset metadata."""

    try:
        target_label = mapping.original_to_output[original_response]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported original label {original_response!r} for sample_id {sample_id}"
        ) from exc
    return {
        "sample_id": str(sample_id),
        "original_response": str(original_response),
        "target_label": target_label,
        "target_index": mapping.output_labels.index(target_label),
    }
