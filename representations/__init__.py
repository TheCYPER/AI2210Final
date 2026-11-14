"""
Representation registry. A model declares `input_kind`; the pipeline looks
up the matching representation here, fits it on training samples only, and
transforms every split with it.

To add a representation: implement fit/transform (see base.Representation)
and register it below.
"""

from typing import Dict, Type

from representations.base import RepresentationContext, TabularInput
from representations.sequence import SequenceInput, SequenceMeta, SequenceRepresentation
from representations.tabular import TabularRepresentation

REPRESENTATIONS: Dict[str, Type] = {
    "tabular": TabularRepresentation,
    "sequence": SequenceRepresentation,
}


def build_representation(kind: str, ctx: RepresentationContext):
    if kind not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation '{kind}'. Available: {sorted(REPRESENTATIONS)}")
    return REPRESENTATIONS[kind](ctx)


__all__ = [
    "REPRESENTATIONS",
    "RepresentationContext",
    "SequenceInput",
    "SequenceMeta",
    "SequenceRepresentation",
    "TabularInput",
    "TabularRepresentation",
    "build_representation",
]
