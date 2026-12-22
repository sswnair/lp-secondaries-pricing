# Formulas and conventions

## Conventions

- Amounts are US dollars, as WSIB reports them. A dash in the report is zero; parentheses are negative.
- Rates are annual and effective unless marked "a quarter". A quarterly rate `r_q` compounds to `(1 + r_q)^4 - 1` a year.
- Projected cash flows fall at quarter ends. A flow at the end of quarter `q` is `t = q / 4` years from the pricing date.
- A price is a fraction of the reference-date NAV: 0.903 is 90.3% of the June 30, 2026 NAV.
- Signs follow the buyer: the price and capital calls are money out, distributions are money in.
- Fund age is the years from the fund's initial investment date (WSIB's column) to the valuation date. Jefferies' age buckets (0-3, 4-6, 7-9, 10-12, 13+) count years as the valuation year less the year of the initial investment.

## 1. Cash flows between two WSIB reports (`wsib.quarterly_flows`)

For a fund in two reports a quarter apart:

```
contribution   C = paid-in(t) - paid-in(t-1)
distribution   D = distributed(t) - distributed(t-1)
gain           G = NAV(t) - NAV(t-1) - C + D
base           B = NAV(t-1) + (C - D) / 2
growth         g = G / B
```

`g` is the Modified Dietz return, with flows at mid-quarter (CFA Institute, GIPS 2020). Paid-in capital includes management fees, so growth is net of fees.

Example: paid-in 60 to 64, distributed 10 to 16, NAV 70 to 72. C = 4, D = 6, G = 72 - 70 - 4 + 6 = 4, B = 70 + (4 - 6) / 2 = 69, g = 4 / 69 = 5.80%.

## 2. Age profiles (`profiles.py`)

Pooled over every buyout fund-quarter in an age bucket (WSIB's own secondary purchases left out, because their initial investment date is the purchase date):

```
contribution rate   c(a) = sum C / sum U(t-1)      share of unfunded called in a quarter
distribution rate   d(a) = sum D / sum NAV(t-1)    share of NAV distributed in a quarter
```

Buckets are one year wide to age 10, then 10-12, 12-15 and 15+.

Growth is a straight line in age, capped at 15 years:

```
g(a) = alpha + beta * min(a, 15) + shift
```

`alpha` and `beta` are fitted by weighted least squares on fund-quarters with a base of at least $1 million, each weighted by its base `B`:

```
beta  = sum w (x - xm)(y - ym) / sum w (x - xm)^2
alpha = ym - beta xm
```

with `xm` and `ym` the weighted means. On the 2023 to 2026 panel, `alpha` is 4.08% a quarter and `beta` is -0.40 points a quarter per year of age (standard error 0.05). Standard errors treat fund-quarters as independent; funds in the same quarter share the market, so the true errors are larger.

## 3. Growth scenarios (`profiles.level_shift`)

A scenario sets the level of growth and keeps the shape by age. The shift makes the NAV-weighted growth of WSIB's buyout book at the reference date compound to the scenario's level `L`:

```
shift = (1 + L)^(1/4) - 1 - sum_i NAV_i g(a_i) / sum_i NAV_i
```

| Scenario | L | Source |
|---|---|---|
| Recent pace | 7.6% | Pooled growth of WSIB's buyout NAV, 13 quarters to June 2026 (geometric mean, compounded) |
| Long-run pace | 13.64% | WSIB private equity program, 10-year return to September 30, 2026 |
| Benchmark pace | 15.85% | The program's 10-year benchmark, MSCI ACWI IMI lagged a quarter plus 300 basis points |

## 4. Projection (`cashflows.project`)

The structure of Takahashi and Alexander (2002). For a fund with NAV `N`, unfunded `U` and age `a` at the start of each quarter:

```
C  = c(a) U
D  = d(a) N
N' = N + C - D + g(a) (N + (C - D) / 2)
U' = U - C
```

The growth term applies `g` to the same base it was estimated on. The horizon is 60 quarters; whatever NAV is left then is paid out at NAV in the last quarter.

Example (c = 10%, d = 5%, g = 2% a quarter, N = 100, U = 50): quarter 1 calls 5, distributes 5, NAV 100 + 5 - 5 + 0.02 x 100 = 102, unfunded 45. Quarter 2 calls 4.5, distributes 5.1, NAV 102 + 4.5 - 5.1 + 0.02 x (102 - 0.3) = 103.434.

## 5. Value, the buyer's IRR and the valuation rate (`pricing.py`, `market.py`)

```
PV_i  = sum_q (D_iq - C_iq) (1 + r)^(-q/4)
V_i   = min(PV_i, NAV_i(0))
value = sum_i V_i / sum_i NAV_i(0)
```

Buyers rarely pay more than NAV for a fund: in the first half of 2023, fewer than 1% of funds were priced above 100% of NAV (Jefferies, July 2023, page 6). So a fund counts at most at its NAV, and a young fund whose projected flows are worth more than that counts at NAV.

Two rates come from one market price `P`, both found with Brent's method on WSIB's buyout funds at the date of the price:

- The buyer's IRR solves `sum_i PV_i = P sum_i NAV_i(0)`, with no cap. It is what a buyer of all the funds at the market price earns if the flows come in as projected.
- The valuation rate solves `sum_i V_i = P sum_i NAV_i(0)`. Each fund is valued at this rate. Because the cap takes value away from the young funds, the rest are valued at a rate a little below the buyer's IRR.

With the cap, the model reproduces Jefferies' buyout prices by age to within 1.9 points in 2023 and 2.4 points in 2024 (root mean square), against 2.9 and 5.2 without it.

Example: two funds with NAVs of 100 and 50 and flows worth 110 and 40 at some rate. Capped, they count at 100 and 40, a value of 140 / 150 = 93.3%; uncapped it would be 150 / 150 = 100%.

The IRR of any set of amounts `a_i` at times `t_i` solves `sum a_i (1 + IRR)^(-t_i) = 0`; MOIC is money received over money paid.

## 6. From the report date to the pricing date (`pricing.market_adjustment`)

WSIB reports NAV a quarter or more after the fact. A secondary price is set on the reference-date NAV, and the buyer gets every call and distribution after that date (the price is adjusted for them at closing), so the projection starts at the reference date. What moves between the reference date and the pricing date is the market. Quarterly pooled buyout NAV returns are regressed on the S&P 500's price return in the same quarter:

```
r_nav(t) = alpha + beta r_S&P(t) + e
```

Over the 13 quarters to June 2026: `alpha` 0.89% a quarter, `beta` 0.20 (standard error 0.06), R-squared 0.51. Adding the prior quarter's return (Dimson, 1979) gives that lag a beta of -0.11, so the model uses the same quarter. With an S&P 500 return `R` from the reference date to the pricing date, each fund's NAV is moved by

```
factor = 1 + beta R
```

and the funds are projected and valued from the moved NAV, stated as a share of the reference-date NAV. `alpha` is left out because the growth scenarios already carry NAV growth.

Example: `beta` 0.20 and the S&P 500 down 4.0%: factor = 1 + 0.20 x (-0.040) = 0.992, so NAV moves down 0.8%.

## 7. Deferred payment (`pricing.deferred_headline`, `pricing.deferred_fraction_for_uplift`)

A fraction `f` of the price paid `T` years after closing. The headline price that leaves the buyer's IRR `r` unchanged:

```
headline = P / (1 - f + f (1 + r)^-T)
```

Jefferies reports the average uplift `u` that deferrals added to headline prices. Solving the formula for `f` gives the share of the price deferred that is worth that uplift to a buyer at `r`:

```
f = (1 - P / (P + u)) / (1 - (1 + r)^-T)
```

Example: cash price 94%, uplift 4 points, `r` 12%, one year: f = (1 - 0.94 / 0.98) / (1 - 1 / 1.12) = 0.0408 / 0.1071 = 38.1%. Check: 0.94 / (1 - 0.381 + 0.381 / 1.12) = 98.0%.

## 8. Value to WSIB

The same projected flows discounted at WSIB's assumed return of 7.25% (ESSB 5357, Chapter 381, Laws of 2025), with no cap. The gap to the market value is what liquidity costs WSIB at that growth pace.

## 9. Did market prices predict the returns that followed? (`backtest.replay_purchase`)

At each purchase date, WSIB's buyout funds are valued at the valuation rate implied by that period's Jefferies price, so together they cost exactly the Jefferies average, with no fund above its NAV. The IRR implied by the price is the buyer's IRR at that date. The buyer then receives each quarter's reported distributions less calls. At the end, what is left is valued at reported NAV, or at its secondary market value at the latest valuation rate:

```
amounts = [-sum p_i NAV_i(0), D_1 - C_1, ..., D_n - C_n + sum m_i NAV_i(n)]
```

## 10. Forecast check (`backtest.forecast_check`)

The profiles are estimated on reports up to September 30, 2024 only. The buyout funds held then are projected seven quarters, and the projected cumulative calls, distributions and ending NAV are compared with what WSIB reported. A benchmark with one contribution rate, one distribution rate and one growth rate for every fund shows what the age profiles add.

## Sources

- Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management 28(2).
- Dimson, E. (1979), "Risk Measurement when Shares are Subject to Infrequent Trading", Journal of Financial Economics 7(2).
- CFA Institute, Global Investment Performance Standards (GIPS) 2020.
