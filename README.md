# ChronoRAG

[![Forecast test](https://github.com/ayushyadavvv/chronorag/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/ayushyadavvv/chronorag/actions/workflows/test.yml)

Forecasts tomorrow's electricity price for every hour in Germany, using **time series foundation models**,
**Pinecone** to find similar days in the past, and **Snowflake** to store, prepare and score everything.

![A week of forecasts against actual prices](assets/forecast.svg)

Electricity is a wild market: in this data, prices range from -500 to +937 EUR per MWh, and on sunny, windy days they
go below zero. Unlike stock prices, they can be forecast, because demand, sun and wind drive them.

## Results

Every day from 1 January to 20 December 2026 was forecast using only what was known before it: 8,496 hours.

| Model | Average error (EUR/MWh) | Error since June 2026 | Battery profit |
|---|---|---|---|
| Same hour last week | 48.76 | 58.60 | 87.3% |
| Toto 2.0, prices only | 24.84 | 28.61 | 94.5% |
| Chronos-2, prices only | 24.66 | 27.94 | 94.7% |
| Similar-day model, but trained on recent days | 20.55 | 24.43 | 95.6% |
| Regression, last 364 days | 19.59 | 23.98 | 97.3% |
| Similar-day model (Pinecone) | 19.00 | 22.59 | 96.4% |
| Chronos-2 + weather and demand | 15.03 | 17.61 | **97.7%** |
| **ChronoRAG (last two, blended)** | **14.91** | **17.60** | 97.6% |

*Battery profit* is what a 1 MW / 2 MWh battery earns by planning with the forecast, compared with perfect foresight.
*Since June 2026* matters because both foundation models were public before then, so they can't have seen those prices.

### What worked, and what didn't

- **24% less error than a strong classic model** (95% interval: 17% to 31%).
- **Context beats size.** Telling Chronos-2 about demand, sun and wind cut its error from 24.7 to 15.0. Without that,
  two of the best-known foundation models lost to a simple regression.
- **Retrieval helped the small model.** Training it on the 150 most *similar* days from Pinecone instead of the 150 most
  *recent* ones cut the error by 7.6% (95% interval: 2.6% to 12.7%). Everything else was identical.
- **Retrieval barely helped the big model.** Blending it in lowered the error by 0.8%, which could be luck (95% interval:
  -0.8% to 2.4%). Feeding it into Chronos-2 as an extra input did not help either, so I left that out.
- **The ranges are a little too narrow.** They should hold 80% of the time, and hold 74%. 2026 was more volatile than
  the months they learned from.

## How it works

```mermaid
flowchart LR
    A[SMARD data: prices, demand, sun, wind] --> B[(Snowflake raw.hourly)]
    B -->|SQL: time zones, clock changes, 24 hours a day| C[mart.hours]
    C -->|one 98-number vector per day| D[(Pinecone)]
    D -->|150 most similar past days| E[Similar-day regression]
    C --> F[Chronos-2 with weather and demand]
    E & F --> G[Blend: recent winners get more say]
    G --> H[Measured 80% range]
    H --> I[(Snowflake ml.forecasts)] --> J[ml.errors: scoring in SQL]
```

| Idea | Why it is there | File |
|---|---|---|
| Foundation models, zero-shot | Forecast without any training on this data | `models.py` |
| Retrieval-augmented forecasting | A windy Sunday should learn from windy Sundays | `retrieve.py` |
| Point-in-time filter in Pinecone | `day_number < today` makes looking ahead impossible | `vectors.py` |
| Blending | No model is best every month | `blend.py` |
| Conformal-style ranges | Don't trust a model's confidence, measure it | `blend.py` |
| Scoring in the warehouse | One SQL query judges every model the same way | `sql/03_scores.sql` |
| Battery test | Turns forecast error into money | `battery.py` |

The strictest test scrambles all future prices and checks that the forecast does not change by a single digit.

## Run it

Python 3.11 or newer. Without any account, this uses a local Snowflake emulator, a small stand-in for Pinecone, and
saved foundation model forecasts. It takes under a minute:

```bash
pip install -r requirements.txt
python -m chronorag.backtest
```

To run Toto 2.0 and Chronos-2 yourself on a normal CPU (Python 3.12, about 20 minutes):

```bash
pip install -r requirements.txt -r requirements-models.txt
python -m chronorag.backtest --fresh
```

### On real Snowflake and Pinecone

1. In a Snowflake worksheet, run [`sql/00_snowflake_setup.sql`](sql/00_snowflake_setup.sql). It creates a small robot
   user with its own database and a limit of 5 credits a month.
2. In GitHub, open **Settings > Secrets and variables > Actions** and add three secrets: `SNOWFLAKE_ACCOUNT`,
   `SNOWFLAKE_TOKEN` and `PINECONE_API_KEY`.
3. Open **Actions > Forecast test > Run workflow**. The job "Real Snowflake and Pinecone" then uses the real services.
   Until the secrets are set, that job is skipped, so real Snowflake and Pinecone have not been tested yet.

## Limits

- Research and learning project, not trading advice. The battery ignores fees, wear and grid charges.
- Some of the official sun and wind forecasts are published in the evening, after the auction at noon. This is common
  in research on this topic, but a real trader would need their own morning forecast, so real errors would be larger.
- The battery test assumes that your own trades don't move the price.
- Choices were made on July to December 2025. 2026 was used only for the final report.

## Sources

- Data: Bundesnetzagentur | SMARD.de, via [energy-charts.info](https://energy-charts.info) (Fraunhofer ISE),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Averaged to hours.
- Models: [Toto 2.0](https://huggingface.co/Datadog/Toto-2.0-313m) (Datadog, 2026) and
  [Chronos-2](https://huggingface.co/amazon/chronos-2) (Amazon, 2025), both Apache 2.0.
- Retrieval for forecasting: [Tire et al., AISTATS 2026](https://proceedings.mlr.press/v300/tire26a.html).
