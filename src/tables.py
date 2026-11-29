# Print and save small result tables without Pandas
import csv
from numbers import Integral, Real
from pathlib import Path


def format_value(value, digits=4):
    """Format one table value as text. Floats are rounded to `digits` decimals."""

    if isinstance(value, bool) or not isinstance(value, Real):
        return str(value)

    if isinstance(value, Integral):
        return str(int(value))

    return f"{float(value):.{digits}f}"


def print_table(rows, digits=4, max_width=60):
    """Print a list of dictionaries as an aligned text table.

    Every dictionary is one row, and its keys are the column names.
    Text columns are left-aligned and number columns are right-aligned.
    `digits` is one number for every column, or a dictionary that maps a
    column name to its number of decimals. Other columns then use 4.
    Text longer than `max_width` characters is cut and ends with "...".
    """

    rows = list(rows)

    if not rows:
        print("(no rows)")
        return

    columns = list(rows[0])
    cells = []

    for row in rows:
        line = []
        for column in columns:
            column_digits = digits.get(column, 4) if isinstance(digits, dict) else digits
            text = format_value(row[column], column_digits)
            if len(text) > max_width:
                text = text[:max_width - 3] + "..."
            line.append(text)
        cells.append(line)

    widths = [
        max(len(column), *(len(line[i]) for line in cells))
        for i, column in enumerate(columns)
    ]
    is_text = [isinstance(rows[0][column], str) for column in columns]

    def align(text, i):
        return text.ljust(widths[i]) if is_text[i] else text.rjust(widths[i])

    print("  ".join(align(column, i) for i, column in enumerate(columns)))
    print("  ".join("-" * width for width in widths))

    for line in cells:
        print("  ".join(align(text, i) for i, text in enumerate(line)))


def save_table(path, rows, digits=4):
    """Save a list of dictionaries to a CSV file.

    Floats are rounded to `digits` decimals and written without trailing zeros.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(list(rows[0]))

        for row in rows:
            writer.writerow([
                repr(round(float(value), digits))
                if isinstance(value, Real) and not isinstance(value, Integral)
                else value
                for value in row.values()
            ])

    return path
