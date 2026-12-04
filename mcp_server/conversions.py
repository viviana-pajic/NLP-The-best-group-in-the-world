"""Convert amounts between the supported metric recipe units."""

from decimal import Decimal
from math import inf

# Each factor converts the unit to grams or millilitres within its group.
UNITS = {
    "g": ("mass", 1),
    "kg": ("mass", 1000),
    "ml": ("volume", 1),
    "l": ("volume", 1000),
}


def convert_units(amount: int | float, from_unit: str, to_unit: str) -> dict:
    """Convert a non-negative amount between g and kg or between ml and l."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount < inf:
        raise ValueError("Amount must be a non-negative, finite number.")

    source = from_unit.strip().lower()
    target = to_unit.strip().lower()
    if source not in UNITS or target not in UNITS:
        raise ValueError("Supported units are g, kg, ml, and l.")

    source_kind, source_factor = UNITS[source]
    target_kind, target_factor = UNITS[target]
    if source_kind != target_kind:
        raise ValueError("Convert between two mass units or two volume units.")

    converted = float(Decimal(str(amount)) * source_factor / target_factor)
    if converted == inf:
        raise ValueError("The converted amount is too large.")

    return {
        "amount": amount,
        "from_unit": source,
        "to_unit": target,
        "converted_amount": converted,
    }
