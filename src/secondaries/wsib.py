"""WSIB's quarterly private equity reports: parsing, checks and the fund panel.

Every quarter the Washington State Investment Board publishes a table of every
private equity fund it has committed to, prepared by Hamilton Lane ("Private
Equity Portfolio Overview by Strategy"). For each fund it gives the initial
investment date, the commitment, paid-in capital, the unfunded commitment, the
current market value (NAV), capital distributed, the total value multiple and
the net IRR. All amounts are in US dollars.

This module turns the text of those reports into one row per fund and quarter,
checks every row and every strategy subtotal, links funds that change name, and
works out each fund's cash flows between two reports.

Conventions
    Amounts are US dollars. A dash in the report is zero. Numbers in
    parentheses are negative. A cash flow is dated at the end of the quarter in
    which the report first shows it. Paid-in capital includes management fees,
    so a fund's gain is net of fees.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd

# Strategy names as the subtotal lines spell them, and the group each belongs
# to. The pricing model is calibrated and applied to buyout funds only.
STRATEGY_GROUPS = {
    "Corporate Finance/Buyout - Large": "buyout",
    "Corporate Finance/Buyout - Mega": "buyout",
    "Corporate Finance/Buyout - Mid": "buyout",
    "Corporate Finance/Buyout - Small": "buyout",
    "Growth Equity": "growth",
    "Venture Capital": "venture",
    "Distressed Debt": "credit",
    "Mezzanine": "credit",
    "Real Estate - Debt": "credit",
    "Special Situations": "other",
    "Co-Investment": "co-investment",
}

COLUMNS = ["quarter", "fund", "strategy", "initial_date", "committed", "paid_in", "unfunded", "nav",
           "distributed", "tvpi", "irr"]

_NUM = r"\(?-?[\d,]+(?:\.\d+)?\)?|-"
_MULT = r"-?[\d.]+x|N/A"
_IRR = r"\(?-?[\d.]+%\)?|[<>] ?-?\d+(?:\.\d+)?%|N/A"
_TAIL = (rf"(?P<committed>{_NUM}) (?P<paid_in>{_NUM}) (?P<unfunded>{_NUM}) (?P<nav>{_NUM}) "
         rf"(?P<distributed>{_NUM}) (?P<total>{_NUM}) (?P<multiple>{_MULT}) (?P<gain>{_NUM}) (?P<irr>{_IRR})$")
ROW = re.compile(rf"^(?P<name>.+?) (?P<date>\d{{1,2}}/\d{{1,2}}/\d{{4}}|N/A) {_TAIL}")
SUBTOTAL = re.compile(rf"^Subtotal (?P<name>.+?) {_TAIL}")
TOTAL = re.compile(rf"^Total Portfolio {_TAIL}")
AS_OF = re.compile(r"As of (\w+ \d{1,2}, \d{4})")
AMOUNTS = ["committed", "paid_in", "unfunded", "nav", "distributed"]


def parse_number(text: str) -> float:
    """A report amount as a float: '1,234' -> 1234.0, '(1,234)' -> -1234.0, '-' -> 0.0.

    An opening parenthesis alone also means negative: the December 2023 report
    prints KKR Asian Fund's NAV as '(2,351,159', and its total value column
    confirms the minus sign."""
    text = text.strip().replace("$", "")
    if text in ("-", ""):
        return 0.0
    negative = text.startswith("(")
    value = float(text.strip("()").replace(",", ""))
    return -value if negative else value


def parse_multiple(text: str) -> float:
    """'1.8x' -> 1.8, '-0.9x' -> -0.9, 'N/A' -> NaN."""
    return float(text[:-1]) if text.endswith("x") else np.nan


def parse_irr(text: str) -> float:
    """'13.54%' -> 0.1354, '(32.52%)' -> -0.3252. 'N/A' and bounds such as
    '> 100%', which are not values, give NaN."""
    text = text.strip()
    if text == "N/A" or text[0] in "<>":
        return np.nan
    negative = text.startswith("(")
    value = float(text.strip("()%")) / 100
    return -value if negative else value


def _amounts(match: re.Match) -> dict:
    out = {key: parse_number(match[key]) for key in AMOUNTS + ["total", "gain"]}
    out["tvpi"] = parse_multiple(match["multiple"])
    out["irr"] = parse_irr(match["irr"])
    return out


def parse_line(line: str) -> dict | None:
    """One fund row of the report, or None if the line is not one."""
    match = ROW.match(line.replace("$", "").strip())
    if not match:
        return None
    date = match["date"]
    return {"fund": match["name"].strip(), "initial_date": None if date == "N/A" else pd.to_datetime(date, format="%m/%d/%Y"),
            **_amounts(match)}


def parse_subtotal(line: str) -> dict | None:
    """A strategy subtotal line, or None."""
    match = SUBTOTAL.match(line.replace("$", "").strip())
    return {"strategy": match["name"].strip(), **_amounts(match)} if match else None


def parse_lines(lines: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """The fund rows and strategy subtotals in a report's lines.

    A fund belongs to the strategy of the next subtotal line. The headings above
    each block are not used, because one of them is spelled differently from its
    subtotal ('Special Situation' against 'Special Situations').

    Returns the rows, the subtotals and any line that holds report amounts but
    could not be read, so that nothing is dropped without notice."""
    rows, subtotals, pending, unread = [], [], [], []
    for raw in lines:
        line = raw.replace("$", "").strip()
        sub = parse_subtotal(line)
        if sub:
            for row in pending:
                row["strategy"] = sub["strategy"]
            rows.extend(pending)
            pending = []
            subtotals.append(sub)
            continue
        row = parse_line(line)
        if row:
            pending.append(row)
        elif re.search(r"\d{1,3},\d{3},\d{3}", line) and not TOTAL.match(line):
            unread.append(line)
    unread.extend(f"(no subtotal follows) {row['fund']}" for row in pending)
    return pd.DataFrame(rows), pd.DataFrame(subtotals), unread


def check_rows(rows: pd.DataFrame, tolerance: float = 2.0) -> pd.DataFrame:
    """Rows whose own arithmetic does not hold: total value = NAV + distributed
    and gain = total value - paid-in, to within `tolerance` dollars of rounding."""
    bad_total = (rows["total"] - rows["nav"] - rows["distributed"]).abs() > tolerance
    bad_gain = (rows["gain"] - rows["total"] + rows["paid_in"]).abs() > tolerance
    return rows[bad_total | bad_gain]


def reconcile(rows: pd.DataFrame, subtotals: pd.DataFrame, tolerance: float = 5.0) -> pd.DataFrame:
    """Each strategy subtotal against the sum of its parsed rows.

    Returns one line per strategy with the largest gap in dollars across the
    five amounts and whether it is within `tolerance` (the report rounds each
    row to the dollar)."""
    out = []
    for sub in subtotals.itertuples(index=False):
        part = rows[rows["strategy"] == sub.strategy] if len(rows) else rows
        gaps = [abs(part[col].sum() - getattr(sub, col)) for col in AMOUNTS] if len(part) else [abs(getattr(sub, c)) for c in AMOUNTS]
        out.append({"strategy": sub.strategy, "funds": len(part), "largest_gap": max(gaps), "ok": max(gaps) <= tolerance})
    return pd.DataFrame(out, columns=["strategy", "funds", "largest_gap", "ok"])


def report_quarter(text: str, path: pathlib.Path | None = None) -> pd.Timestamp:
    """The quarter end a report covers, from its 'As of' line, or from a file
    name such as ir063026.pdf."""
    match = AS_OF.search(text)
    if match:
        return pd.to_datetime(match[1], format="%B %d, %Y")
    if path is not None and re.fullmatch(r"ir\d{6}", path.stem):
        return pd.to_datetime(path.stem[2:], format="%m%d%y")
    raise ValueError("cannot tell which quarter the report covers")


def read_pdf_lines(path: pathlib.Path) -> list[str]:
    """The text lines of every page of a report, read with pdfplumber."""
    try:
        import pdfplumber
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise SystemExit("Reading the WSIB PDFs needs pdfplumber: pip install -e '.[pdf]'") from err
    lines = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            lines.extend((page.extract_text() or "").splitlines())
    return lines


def parse_report(lines: list[str], path: pathlib.Path | None = None) -> tuple[pd.DataFrame, dict]:
    """One report as panel rows, after every check. Raises ValueError if a
    subtotal does not reconcile or a line with amounts cannot be read, rather
    than build the panel on rows that may be wrong."""
    quarter = report_quarter("\n".join(lines[:40]), path)
    rows, subtotals, unread = parse_lines(lines)
    name = path.name if path else str(quarter.date())
    if unread:
        raise ValueError(f"{name}: {len(unread)} lines could not be read, e.g. {unread[0][:120]}")
    if rows.empty:
        raise ValueError(f"{name}: no fund rows found")
    unknown = sorted(set(rows["strategy"]) - set(STRATEGY_GROUPS))
    if unknown:
        raise ValueError(f"{name}: strategies not in STRATEGY_GROUPS: {unknown}")
    checks = reconcile(rows, subtotals)
    if not checks["ok"].all():
        bad = checks[~checks["ok"]].iloc[0]
        raise ValueError(f"{name}: subtotal for {bad['strategy']} is off by ${bad['largest_gap']:,.0f}")
    odd = check_rows(rows)
    rows.insert(0, "quarter", quarter)
    summary = {"quarter": quarter, "funds": len(rows), "strategies": len(subtotals), "rows_with_odd_totals": len(odd),
               "nav": rows["nav"].sum()}
    return rows[COLUMNS], summary


def build_panel(paths: list[pathlib.Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every report stacked into one panel, with a summary line per report."""
    frames, summaries = [], []
    for path in sorted(paths):
        rows, summary = parse_report(read_pdf_lines(path), path)
        frames.append(rows)
        summaries.append(summary)
    panel = pd.concat(frames, ignore_index=True).sort_values(["quarter", "strategy", "fund"], kind="mergesort")
    return panel.reset_index(drop=True), pd.DataFrame(summaries)


def write_panel(panel: pd.DataFrame, path: pathlib.Path) -> None:
    """The panel as CSV: amounts in whole dollars as the report prints them,
    the multiple to one decimal and the IRR to four."""
    out = panel[COLUMNS].copy()
    out["quarter"] = pd.to_datetime(out["quarter"]).dt.strftime("%Y-%m-%d")
    out["initial_date"] = pd.to_datetime(out["initial_date"]).dt.strftime("%Y-%m-%d")
    for col in AMOUNTS:
        out[col] = out[col].round().astype("int64")
    out["tvpi"] = out["tvpi"].round(1)
    out["irr"] = out["irr"].round(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def read_panel(path: pathlib.Path) -> pd.DataFrame:
    panel = pd.read_csv(path)
    missing = set(COLUMNS) - set(panel.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    panel["quarter"] = pd.to_datetime(panel["quarter"])
    panel["initial_date"] = pd.to_datetime(panel["initial_date"])
    panel["fund"] = panel["fund"].astype(str)
    panel["strategy"] = panel["strategy"].astype(str)
    return panel


def name_key(name: str) -> str:
    """A fund name reduced to lower-case letters and digits, so that 'Fund V,
    L.P.' and 'Fund V L.P' match."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def link_funds(panel: pd.DataFrame, tolerance: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each fund one identity across the reports.

    Names that differ only in punctuation, spacing or case are one fund. Then,
    between two reports in a row, a fund that disappears and one that appears
    with the same initial investment date and strategy are one fund renamed if
    the commitments or the paid-in capital agree to within `tolerance` of the
    commitment. Commitments in euros move with the exchange rate, which is why
    either amount may match. Each fund keeps its latest name.

    Returns the panel with `fund_id` and `fund` (latest name) and a table of
    the renames found."""
    panel = panel.copy()
    panel["key"] = panel["fund"].map(name_key)
    dupes = panel[panel.duplicated(["quarter", "key"], keep=False)]
    if len(dupes):
        raise ValueError(f"two funds share a name in one report: {sorted(set(dupes['fund']))[:4]}")
    quarters = sorted(panel["quarter"].unique())
    renamed, links = {}, []
    for before, after in zip(quarters, quarters[1:]):
        a = panel[panel["quarter"] == before].set_index("key")
        b = panel[panel["quarter"] == after].set_index("key")
        new = list(b.index.difference(a.index))
        for key in a.index.difference(b.index):
            old = a.loc[key]
            if pd.isna(old["initial_date"]):
                continue
            best, best_gap = None, None
            for cand in new:
                row = b.loc[cand]
                if row["initial_date"] != old["initial_date"] or row["strategy"] != old["strategy"]:
                    continue
                scale = max(abs(old["committed"]), 1.0)
                gap_paid = abs(row["paid_in"] - old["paid_in"])
                if abs(row["committed"] - old["committed"]) > tolerance * scale and gap_paid > tolerance * scale:
                    continue
                if best_gap is None or gap_paid < best_gap:
                    best, best_gap = cand, gap_paid
            if best is not None:
                new.remove(best)
                renamed[key] = best
                links.append({"quarter": pd.Timestamp(after), "old_name": old["fund"], "new_name": b.loc[best, "fund"]})

    def final(key: str) -> str:
        seen = set()
        while key in renamed and key not in seen:
            seen.add(key)
            key = renamed[key]
        return key

    panel["fund_id"] = panel["key"].map(final)
    latest = panel.sort_values("quarter").groupby("fund_id")["fund"].last()
    panel["fund"] = panel["fund_id"].map(latest)
    panel["group"] = panel["strategy"].map(STRATEGY_GROUPS)
    panel["secondary_purchase"] = panel["fund"].str.contains("secondary", case=False)
    return panel.drop(columns="key"), pd.DataFrame(links, columns=["quarter", "old_name", "new_name"])


def quarterly_flows(panel: pd.DataFrame) -> pd.DataFrame:
    """Each fund's cash flows and gain between two reports a quarter apart.

    contribution  C = paid-in(t) - paid-in(t-1)
    distribution  D = distributed(t) - distributed(t-1)
    gain          G = NAV(t) - NAV(t-1) - C + D
    base          B = NAV(t-1) + (C - D) / 2
    growth        g = G / B        (Modified Dietz, flows at mid-quarter)

    The Modified Dietz return is the GIPS standard approximation for a period
    with external cash flows (CFA Institute, GIPS 2020, provision 2.A.17).
    Age is in years from the fund's initial investment date to the start of the
    quarter. A negative contribution is capital returned and recalled later;
    it is kept as reported. Requires `fund_id` from link_funds."""
    cols = ["fund_id", "quarter", "paid_in", "distributed", "nav", "unfunded", "committed"]
    p = panel.sort_values(["fund_id", "quarter"]).copy()
    prev = p.groupby("fund_id")[cols[1:]].shift()
    prev.columns = ["prev_" + c for c in prev.columns]
    p = pd.concat([p, prev], axis=1)
    step = p["prev_quarter"].notna() & (p["quarter"] == p["prev_quarter"] + pd.offsets.QuarterEnd(1))
    f = p[step].copy()
    f["contribution"] = f["paid_in"] - f["prev_paid_in"]
    f["distribution"] = f["distributed"] - f["prev_distributed"]
    f["gain"] = f["nav"] - f["prev_nav"] - f["contribution"] + f["distribution"]
    f["base"] = f["prev_nav"] + 0.5 * (f["contribution"] - f["distribution"])
    f["growth"] = np.where(f["base"] > 0, f["gain"] / f["base"].where(f["base"] > 0), np.nan)
    f["age"] = (f["prev_quarter"] - f["initial_date"]).dt.days / 365.25
    keep = ["fund_id", "fund", "strategy", "group", "secondary_purchase", "initial_date", "quarter", "prev_quarter", "age",
            "prev_nav", "prev_unfunded", "prev_paid_in", "prev_distributed", "nav", "unfunded",
            "contribution", "distribution", "gain", "base", "growth"]
    return f[keep].reset_index(drop=True)
