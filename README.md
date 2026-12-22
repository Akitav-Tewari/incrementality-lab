# Incrementality lab

How much did a campaign actually add? This project works through the five measurement problems a marketing analytics team meets most often, from sizing an A/B test to judging a feature rolled out state by state, and checks every method on simulated data where the true answer is known.

Most write-ups apply a method once and report the number. Here each method is run hundreds of times on fresh simulated data, so it is clear whether it finds the right answer on average and whether its intervals are as reliable as they claim. Where a method fails, the failure is shown.

**Live dashboard:** [akitav-incrementality-lab.streamlit.app](https://akitav-incrementality-lab.streamlit.app) has a sample size calculator with CUPED, a peeking simulator, a holdout simulator and the results below.

| Question | Method | Finding |
|---|---|---|
| How long must the A/B test run, and can we stop early? | Power analysis, O'Brien-Fleming boundaries | Checking daily and stopping at p < 0.05 gives 27% false positives, not 5% |
| Can the same test run on fewer users? | CUPED | 31% fewer users for the same precision, same average answer |
| Did retargeting pay for itself? | Randomised holdout | Last-click credit overstated the return 4.4 times |
| Did a five-city campaign work? | Synthetic control with placebo inference | Recovered a 6% lift where before-and-after said -7% |
| Did free shipping, switched on state by state, work? | Event study, Callaway-Sant'Anna | Plain two-way fixed effects understated it by a fifth |

## 1. Test sizing and the cost of peeking

![Peeking](reports/figures/peeking.png)

A checkout test with a 3% conversion rate needs 53,211 visitors per arm to detect a 10% relative lift with 80% power. Over 20,000 simulated tests the formula delivered what it promised: 4.9% false positives with no real difference, 80.6% power at exactly a 10% lift.

Then the same tests were checked once a day for 28 days, stopping at the first p < 0.05. **27% of tests with no real difference were declared winners.** O'Brien-Fleming boundaries fix this. They demand |z| above 11.3 on day 1, falling to 2.14 on day 28, which held false positives at 5.0% while keeping 78% power (against 81% for a test that never stops early). When they found the effect, they stopped on day 19 on average, nine days early.

## 2. CUPED: same answer, fewer users

![CUPED](reports/figures/cuped.png)

CUPED adjusts each customer's test-period spend using their own spend before the test, removing the part of the variation that has nothing to do with the treatment. In the simulation (60,000 customers per arm, 14-day test, true effect Rs 14.7 per customer), pre-period spend correlates 0.55 with test-period spend, so CUPED should remove 0.55² ≈ 31% of the variance.

| Over 1,000 experiments | Average estimate | Spread (sd) | 95% intervals that contain the truth | Detects the effect |
|---|---|---|---|---|
| Plain difference in means | Rs 14.8 | Rs 5.3 | 95.8% | 79% |
| CUPED | Rs 14.7 | Rs 4.3 | 94.8% | 92% |

Both are unbiased and both intervals are honest. CUPED's are narrower, which is worth either 13 points of power or 31% less traffic.

## 3. Retargeting: last-click attribution against a holdout

![Attribution vs holdout](reports/figures/attribution_vs_holdout.png)

Retargeting targets people who were already likely to buy, so many of the conversions it is credited with would have happened anyway. The simulation has 800,000 people with varying purchase intent; the campaign adds 0.3 percentage points to each exposed person's chance of buying. 15% of the audience is held out at random.

* Last-click attribution credits the campaign with Rs 7.77 of revenue per rupee spent. The true incremental return is Rs 1.75.
* The holdout comparison estimated Rs 2.32 in this example, with a 90% interval of 1.37 to 3.26.
* Over 200 simulated campaigns, the holdout estimate was unbiased (average error -0.002), its 90% interval contained the truth 92% of the time, and the effect was detected in 98% of campaigns. Last-click overstated the return 4.4 times on average.

## 4. Geo test: synthetic control for a five-city campaign

![Synthetic control](reports/figures/geo_synthetic_control.png)

A campaign runs in Pune, Hyderabad, Ahmedabad, Jaipur and Lucknow for 28 days in November, with no randomised control group. Simulated daily sales for 40 cities include city size and growth, the festive season (Diwali falls two weeks before launch), metro sale events, the monsoon, day-of-week patterns and autocorrelated noise. The campaign cities were picked because they were growing faster than similar cities, as often happens in practice.

Synthetic control builds a stand-in for the campaign cities: a weighted blend of the other 35 whose sales tracked them closely for the 28 weeks before launch. To judge whether the gap after launch is real, the same method is run on 1,000 random groups of untreated cities, where the true effect is zero.

In this example the estimate is **6.5% against a true 6%**, with a 90% interval of 3.8% to 10.7% (placebo p = 0.001). Before-and-after says **-7.4%**, because the weeks just before launch include Diwali.

| Over 200 simulated markets, true lift 6% | Average estimate | Spread (sd) |
|---|---|---|
| Before and after | -7.9% | 1.5% |
| Difference in differences against all other cities | 6.5% | 2.1% |
| Synthetic control | 6.2% | 1.6% |

Synthetic control's 90% interval contained the truth 92.5% of the time, and with no campaign it raised a false alarm (p < 0.10) in 4.5% of markets.

![Geo power](reports/figures/geo_power.png)

**Planning.** A 28-day test detects a 6% lift 96% of the time but a 3% lift only 44% of the time. Running for 42 days lifts that to 60%. A brand expecting a 3% effect needs more cities or a longer test.

**Where it breaks.** In a stress test where the campaign cities grow far faster than every other city, no weighted blend can keep up, and synthetic control overstated the lift by 2.9 points on average (difference in differences by 1.4). Synthetic control can only interpolate between real cities; before trusting it, check that some untreated cities resemble the treated ones.

## 5. Staggered rollouts: two-way fixed effects against Callaway-Sant'Anna

![Event study](reports/figures/did_event_study.png)

Free shipping is switched on across 28 Indian states, and weekly orders are tracked for a year. Three versions of the same world:

* **Parallel trends, one launch date.** 10 states switch on in week 27; the effect is a constant 5%.
* **Launch states already growing faster.** The same, but the chosen states were on a steeper path before launch.
* **Three launch waves.** Six states each in weeks 14, 27 and 40; the effect starts at 2% and grows by 0.5 points a week to a 10% ceiling; 10 states never switch on.

| Over 300 simulated panels | Static TWFE: average error | TWFE: 95% intervals that contain the truth | Callaway-Sant'Anna: average error | C-S: 95% coverage |
|---|---|---|---|---|
| Parallel trends, one launch date | +0.001 | 95% | 0.000 | 93% |
| Launch states already growing faster | +0.066 | 0% | +0.032 | 34% |
| Three launch waves, effect grows | -0.015 | 46% | 0.000 | 94% |

**Staggered timing.** With one launch date both methods are right. With three waves and a growing effect, the static two-way fixed effects (TWFE) regression understates the true average effect of 0.073 by 0.015, a fifth of it, and its intervals contain the truth less than half the time. It does this because states that launched earlier act as controls for later ones while their own effect is still growing. Callaway-Sant'Anna compares each launch wave only with states that never switch on, and is unbiased.

**Pre-existing trends.** Neither method can fix states that were already growing faster; that has to be caught before trusting either. The usual check is an event study: if the "effects" before launch are not zero, trends were not parallel. With only 28 states the standard clustered Wald test for that is unreliable: it raised false alarms in 30% of panels where trends really were parallel. A wild cluster bootstrap (Rademacher weights by state, with the null imposed) brought that to 6.7%, and still flagged the pre-trend in 55% of the panels where it was real.

## How it was checked

* Every method is run on many independent simulated datasets with a known true effect: bias, interval coverage, false positive rate and power are measured, not assumed.
* The TWFE estimate and clustered standard error match statsmodels to six significant figures; with a single launch wave, Callaway-Sant'Anna reduces to the hand-computed 2x2 comparison; one wild bootstrap draw matches a direct refit.
* Simulations use fixed seeds, so `python run_lab.py` reproduces every number here.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-full.txt
python -m pytest -q                  # 26 tests, under 10 seconds
python run_lab.py                    # every study at full size, about 3 minutes; writes outputs/ and the charts
python run_lab.py --quick            # small version, about 10 seconds
streamlit run app/streamlit_app.py   # the dashboard
```

## Project layout

```
lab/
  power.py      sample sizes, simulated error rates, O'Brien-Fleming boundaries
  cuped.py      CUPED adjustment and the simulated customers
  lift.py       retargeting audience, last-click credit, holdout estimate
  geo.py        daily sales for 40 Indian cities, with a campaign of known size
  synth.py      synthetic control and placebo inference
  states.py     weekly orders for 28 states, in three versions
  did.py        TWFE, event study with a wild cluster bootstrap pre-trend test, Callaway-Sant'Anna
  studies.py    the five studies, each with its Monte Carlo check
run_lab.py      runs everything, writes outputs/ and reports/figures/
app/            Streamlit dashboard
outputs/        results.json and the tables behind every chart
tests/
```

## Notes

* All data is simulated, on purpose: with real data the true effect is unknown, so there is no way to tell whether a method got it right. City and state names add realism; the numbers are not real sales.
* Callaway-Sant'Anna here uses never-treated states as controls and the week before each wave's launch as its base period, with standard errors from resampling states within launch waves.
* The geo test's p-values come from placebo groups of five random untreated cities, so they describe how unusual the estimate is compared with groups where nothing happened.

## Author

Akitav Tewari, [akitavtewari.com](https://akitavtewari.com), [LinkedIn](https://www.linkedin.com/in/akitav-tewari)

MIT licence.
