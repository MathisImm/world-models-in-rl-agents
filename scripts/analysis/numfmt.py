"""One rounding and formatting rule for every number the paper prints: the generated tables and the text's checked claims.

Rounding is half-up on the number's shortest decimal form (repr), so 0.125 prints as 0.13 and 2.675 as 2.68 - what a
reader rounding the typed value would get, and the rule check_claims.py applies to the text. Python's own formatting
rounds the binary value instead (0.125 -> 0.12, 2.675 -> 2.67), so a table and the text could disagree at ties; every
table generator formats through fmt() instead (15 Oct 2026). A value that rounds to zero prints without a minus sign.

PLACES holds the decimals per kind of quantity, the one place to change them; table generators name the kind
(fmt(x, PLACES["gain"])) rather than a number of decimals. Non-finite values are refused: a table that may hold a gap
must handle it before formatting.
"""
import decimal
import math

PLACES = {
    "gain": 2,          # relative gains, shares of error removed, shares accounted for, phase shares
    "share": 2,         # shares of trips or events (0-1), efficiency, retrace share
    "tiles": 1,         # errors and distances in tiles
    "points": 0,        # differences in percentage points
    "per_life": 1,      # trips per life
    "accuracy": 3,      # accuracy per coordinate (the spawn table: small gains)
    "r2": 2,            # R^2 of a read-out (the body read-out table)
    "level": 1,         # body levels (0-100) and errors on them
}


def rounded(value, places):
    """value rounded half-up to places decimals, as a Decimal (exact; compare or format it, do not re-round)."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"cannot round {value!r}")
    return decimal.Decimal(repr(v)).quantize(decimal.Decimal(1).scaleb(-places), rounding=decimal.ROUND_HALF_UP)


def fmt(value, places, sign=False, tex=True, leading_zero=True):
    """The printed number: rounded half-up, minus as $-$ (tex) or -, '+' on positive values with sign=True, the
    leading zero dropped with leading_zero=False (.037), no minus on a value that rounds to zero."""
    q = rounded(value, places)
    text = format(abs(q), f".{places}f")
    if not leading_zero and text.startswith("0."):
        text = text[1:]
    if q < 0:
        return ("$-$" if tex else "-") + text
    return ("+" if sign else "") + text
