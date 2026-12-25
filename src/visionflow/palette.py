"""How each class is named and coloured. The one definition: the annotator uses it and the page fetches it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClassStyle:
    name: str
    plural: str
    color: str  # #rrggbb

    @property
    def bgr(self) -> tuple[int, int, int]:
        value = int(self.color[1:], 16)
        return value & 0xFF, value >> 8 & 0xFF, value >> 16


#: The order was validated for colour-blind separation between neighbours.
CLASS_STYLES: tuple[ClassStyle, ...] = (
    ClassStyle("person", "people", "#08a8d6"),
    ClassStyle("car", "cars", "#d98606"),
    ClassStyle("motorcycle", "motorcycles", "#8b5cf6"),
    ClassStyle("bicycle", "bicycles", "#65a33d"),
    ClassStyle("bus", "buses", "#ec4899"),
    ClassStyle("truck", "trucks", "#4f7af0"),
)
