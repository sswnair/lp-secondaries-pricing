"""Command line interface.

    secondaries download    fetch WSIB's reports and the FRED series into data/cache
    secondaries panel       read the cached WSIB reports into data/wsib/panel.csv
    secondaries run         value WSIB's buyout funds and write output/report.html
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from . import __version__

EXIT_OK, EXIT_ERROR = 0, 1


def vintage_range(text: str) -> tuple[int, int]:
    parts = text.replace(" ", "").split("-")
    if len(parts) != 2 or not all(p.isdigit() and len(p) == 4 for p in parts):
        raise argparse.ArgumentTypeError("vintages look like 2012-2017")
    lo, hi = int(parts[0]), int(parts[1])
    if lo > hi:
        raise argparse.ArgumentTypeError("the first vintage must not be after the second")
    return lo, hi


def rate(text: str) -> float:
    value = float(text)
    if value > 1:
        raise argparse.ArgumentTypeError("give rates as decimals: 0.15 for 15%")
    return value


def cmd_download(args) -> int:
    from .sources import download_all

    download_all(args.cache, refresh=args.refresh)
    return EXIT_OK


def cmd_panel(args) -> int:
    from . import sources, wsib

    paths = sources.cached_wsib_reports(args.cache)
    if not paths:
        print(f"No WSIB reports in {args.cache / 'wsib'}: run `secondaries download` first.", file=sys.stderr)
        return EXIT_ERROR
    panel, summary = wsib.build_panel(paths)
    for row in summary.sort_values("quarter").itertuples():
        print(f"{row.quarter:%Y-%m-%d}: {row.funds} funds, {row.strategies} strategy subtotals reconciled, NAV ${row.nav / 1e9:,.2f}bn")
    wsib.write_panel(panel, args.out)
    print(f"Panel: {args.out} ({len(panel)} rows)")
    return EXIT_OK


def cmd_run(args) -> int:
    from . import pipeline
    from .data import load_dataset
    from .report import headline, write_outputs

    ds = load_dataset(sample=args.sample, cache=args.cache, data=args.data, pricing_date=args.pricing_date)
    for note in ds.notes:
        print(note)
    options = pipeline.Options(vintages=args.vintages, min_nav=args.min_nav * 1e6, rate=args.rate, scenario=args.scenario)
    results = pipeline.run(ds, options)
    path = write_outputs(results, args.out)
    h = headline(results)
    print(f"Valued {h['funds']} WSIB buyout funds (vintages {h['vintage_from']} to {h['vintage_to']}): "
          f"NAV ${h['nav'] / 1e9:,.2f}bn on {h['reference_date']}, unfunded ${h['unfunded'] / 1e9:,.2f}bn.")
    print(f"Market: Jefferies {h['market_period']} buyout price {h['market_price']:.0%} implies a buyer's IRR of "
          f"{h['market_rates']['recent']:.1%} (recent pace), {h['market_rates']['base']:.1%} (long-run), "
          f"{h['market_rates']['upside']:.1%} (benchmark).")
    print(f"Value on {h['pricing_date']}, each fund at {h['valuation_rate']:.2%} ({h['rate_source']} rate): {h['value']:.1%} of NAV, "
          f"${h['value_dollars'] / 1e9:,.2f}bn. Buyer's IRR {h['irr']['recent']:.1%} / {h['irr']['base']:.1%} / "
          f"{h['irr']['upside']:.1%} (recent / long-run / benchmark).")
    print(f"S&P 500 since the reference date {h['sp500_since_reference']:+.1%}; NAV adjusted {h['market_adjustment'] - 1:+.2%}.")
    print(f"Report: {path}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="secondaries", description="Price LP interests in buyout funds for a secondary sale.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="fetch WSIB's reports and the FRED series into the cache")
    d.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"))
    d.add_argument("--refresh", action="store_true", help="download WSIB's reports again even if they are cached (the FRED series are always downloaded again)")
    d.set_defaults(func=cmd_download)

    p = sub.add_parser("panel", help="read the cached WSIB reports into the panel CSV")
    p.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/wsib/panel.csv"))
    p.set_defaults(func=cmd_panel)

    r = sub.add_parser("run", help="value WSIB's buyout funds and write the report")
    r.add_argument("--sample", action="store_true", help="use data/sample instead of the FRED downloads (offline)")
    r.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"))
    r.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    r.add_argument("--out", type=pathlib.Path, default=pathlib.Path("output"))
    r.add_argument("--vintages", type=vintage_range, default=None, help="value only these vintages, e.g. 2012-2017 (default: every buyout fund)")
    r.add_argument("--min-nav", type=float, default=1.0, help="smallest interest valued, $m of NAV (default 1)")
    r.add_argument("--rate", type=rate, default=None,
                   help="discount at this rate instead of the market-implied rate, as a decimal (0.15)")
    r.add_argument("--scenario", choices=["recent", "base", "upside"], default="base", help="growth case for the value (default base)")
    r.add_argument("--pricing-date", default=None, help="value on this date instead of the last FRED close (YYYY-MM-DD)")
    r.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_ERROR
