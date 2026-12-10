"""Convert amounts between the supported metric recipe units."""

from decimal import Decimal
from math import inf

# Each factor converts the unit to grams or millilitres within its group.
UNITS = {
    "g": ("mass", 1),
    "kg": ("mass", 1000),
    "ml": ("volume", 1),
    "l": ("volume", 1000),
    "oz": ("mass", Decimal("28.349523125")),
    "lb": ("mass", Decimal("453.59237")),
    "cup": ("volume", Decimal("236.5882365")),
    "tbsp": ("volume", Decimal("14.78676478125")),
    "tsp": ("volume", Decimal("4.92892159375")),
    "fl oz": ("volume", Decimal("29.5735295625")),
    "imperial fl oz": ("volume", Decimal("28.4130625")),
}

WEIGHT_CHART = "https://www.kingarthurbaking.com/learn/ingredient-weight-chart"
CUP_MASSES = {"all-purpose flour": 120, "almond flour": 96, "rolled oats": 89}


def convert_units(amount: int | float, from_unit: str, to_unit: str, ingredient: str | None = None) -> dict:
    """Convert within one dimension or use a documented ingredient cup weight."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount < inf:
        raise ValueError("Amount must be a non-negative, finite number.")

    source = from_unit.strip().lower()
    target = to_unit.strip().lower()
    if source not in UNITS or target not in UNITS:
        raise ValueError("Unsupported measurement unit.")

    source_kind, source_factor = UNITS[source]
    target_kind, target_factor = UNITS[target]
    base = Decimal(str(amount)) * source_factor
    metadata = {}
    if source_kind != target_kind:
        name = " ".join((ingredient or "").lower().strip().split())
        name = {"all purpose flour": "all-purpose flour", "ap flour": "all-purpose flour"}.get(name, name)
        if name not in CUP_MASSES:
            raise ValueError("Cross-unit conversions need a supported ingredient weight, such as all-purpose flour.")
        density = Decimal(CUP_MASSES[name]) / UNITS["cup"][1]
        base = base * density if source_kind == "volume" else base / density
        metadata = {"approximate": True, "ingredient": name, "source": WEIGHT_CHART,
                    "assumption": f"{CUP_MASSES[name]} g per US cup of {name}. Packing and product can change the weight."}
    elif {source, target} & {"cup", "tbsp", "tsp", "fl oz", "imperial fl oz"}:
        metadata["assumption"] = "Household volume uses US measures unless marked imperial."
    converted = float(base / target_factor)
    if converted == inf:
        raise ValueError("The converted amount is too large.")

    return {
        "amount": amount,
        "from_unit": source,
        "to_unit": target,
        "converted_amount": converted,
        **metadata,
    }
