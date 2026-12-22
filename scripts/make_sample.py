"""Writes data/sample/ from the FRED files in data/cache/.

Run it after `secondaries download` when the WSIB panel gains a quarter, so
that `secondaries run --sample` and the tests can run offline on the new
reference date. The sample holds S&P 500 quarterly returns, 10-year Treasury
yields and one pricing day. It holds no S&P 500 levels, which S&P Dow Jones
Indices does not allow to be republished.

    python scripts/make_sample.py
    python scripts/make_sample.py --pricing-date 2026-12-17
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd

from secondaries import data, wsib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"))
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument("--pricing-date", default=None)
    args = parser.parse_args()
    reference = wsib.read_panel(args.data / "wsib" / "panel.csv")["quarter"].max()
    pricing = pd.Timestamp(args.pricing_date) if args.pricing_date else None
    data.write_sample(args.cache, args.data / "sample", reference, pricing)
    print(f"Sample written to {args.data / 'sample'} for reference date {reference:%Y-%m-%d}")


if __name__ == "__main__":
    main()
