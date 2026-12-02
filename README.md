<div align="center">

# CRDPD - PD Scorecard & IFRS 9 Staging Intelligence
### WoE Logistic Scorecards, Calibrated LightGBM Challenger, SICR Staging, Lifetime ECL & Basel IRB Retail Capital (Home Credit)

<br/>

![Data](https://img.shields.io/badge/Data-Home%20Credit%20(4%20tables)-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Gini](https://img.shields.io/badge/Challenger%20Gini-0.558-0F766E?style=flat-square)
![Scorecard](https://img.shields.io/badge/WoE%20Scorecard%20Gini-0.518%20%C2%B7%20PSI%200.0002-0F766E?style=flat-square)
![IFRS9](https://img.shields.io/badge/IFRS%209%20Staged%20ECL-%2B12.5%25-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

**A retail credit-risk system covering the full regulatory chain: from a points-based Weight-of-Evidence scorecard a credit committee can read, to an IFRS 9 stage allocation with lifetime expected credit loss, to Basel IRB capital, on 307,511 real Home Credit applicants.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>307,511</h2><sub>applicants (8.07% default rate)</sub></td>
<td align="center"><h2>17.0M</h2><sub>bureau, prior-application & instalment rows</sub></td>
<td align="center"><h2>0.558</h2><sub>LightGBM + isotonic Gini (test)</sub></td>
<td align="center"><h2>0.518</h2><sub>explainable WoE scorecard Gini</sub></td>
<td align="center"><h2>×2.29</h2><sub>Stage 2 vs Stage 1 default rate</sub></td>
<td align="center"><h2>+12.5%</h2><sub>ECL uplift from IFRS 9 staging</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Validation Protocol](#problem--validation-protocol)
2. [System Architecture](#system-architecture)
3. [Variable Dictionary & Hyperparameters](#variable-dictionary--hyperparameters)
4. [PD Model Validation (61,503 held-out loans)](#pd-model-validation-61503-held-out-loans)
5. [Scorecard Rank-Ordering](#scorecard-rank-ordering)
6. [IFRS 9 Staging, ECL & IRB Capital](#ifrs-9-staging-ecl--irb-capital)
7. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
8. [Quickstart & Reproduction](#quickstart--reproduction)
9. [Scientific Conclusion](#scientific-conclusion)

---

## Problem & Validation Protocol

A retail lender needs three numbers per loan: a **score** to decide, a **calibrated PD** to price and provision, and a **stage** to choose between 12-month and lifetime ECL under IFRS 9. Regulators expect the decision model to be explainable, which is why WoE scorecards still dominate production despite stronger black-box challengers. `CRDPD` quantifies what that explainability costs and how the PD then flows into provisions and capital.

1. **Three-way stratified split**: train `196,806` / isotonic calibration `49,202` / test `61,503`. Home Credit carries no application date, so the split is stratified rather than out-of-time; the calibration slice is never seen by the booster.
2. **Origination vs reporting-date PD**: the *origination scorecard* uses only the application form and external scores; the *behavioural* models add bureau leverage and delinquency, prior refusals and instalment repayment history. The ratio of the two PDs drives the Significant Increase in Credit Risk (SICR) test.
3. **Leakage guards**: the `DAYS_EMPLOYED = 365243` pensioner sentinel is mapped to `NaN` with an explicit flag; the staging flags (`is_dpd_backstop`) are never model inputs; WoE bins and Information Values are fitted on training rows only.

---

## System Architecture

```mermaid
flowchart LR
    A["application_train · bureau · previous_application · installments_payments"] --> B["Origination ratios & behavioural aggregates"]
    B --> C["WoE Scorecard (origination)"]
    B --> D["WoE Scorecard (behavioural) + points scaling"]
    B --> E["LightGBM + isotonic calibration"]
    C --> F["SICR: PD now ≥ 2× origination PD & ≥ 5%"]
    E --> F
    F --> G["Stage 1 / 2 / 3, lifetime ECL, Basel IRB capital"]
    D --> H["Gini · KS · ECE · PSI validation"]
    E --> H
    G --> I["300 DPI PNGs & Plotly dashboard"]
    H --> I

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style D fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style F fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style G fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

---

## Variable Dictionary & Hyperparameters

| Family | Features | Meaning |
|---|---|---|
| **External scores** | `ext_source_1/2/3`, `ext_source_mean` | Third-party bureau scores (strongest IV: 0.61 for the mean) |
| **Affordability** | `credit_to_income`, `annuity_to_income`, `credit_to_goods`, `term_months` | Leverage, payment burden, loan-to-value, implied tenor |
| **Stability** | `age_years`, `employed_years`, `is_pensioner_sentinel`, `registration_years`, `id_publish_years`, `phone_change_years` | Life-cycle and residential / identity stability |
| **Bureau** | `bureau_loan_count`, `bureau_active_count`, `bureau_debt_to_credit`, `bureau_current_dpd_max`, `bureau_overdue_sum`, `bureau_prolong_count` | External exposure, leverage and current delinquency |
| **Prior applications** | `prev_application_count`, `prev_refused_rate`, `prev_granted_ratio_mean`, `prev_days_since_last` | Home Credit relationship and past refusals |
| **Repayment behaviour** | `inst_late_rate`, `inst_dpd_max`, `inst_dpd_mean`, `inst_dpd30_last_year`, `inst_underpaid_rate` | Days past due and partial payments on earlier loans |

| Hyperparameter | Value | Purpose |
|---|---|---|
| `min_information_value` | `0.02` | Drop characteristics with no predictive power |
| `scorecard_base_points` / `base_odds` / `pdo` | `600` / `50:1` / `20` | Industry points scaling |
| `sicr_relative_multiple` / `sicr_absolute_floor` | `2.0×` / `5%` | IFRS 9 SICR rule |
| `dpd_backstop_days` | `30` | IFRS 9 rebuttable presumption |
| `lgd_unsecured` | `45%` | Basel F-IRB senior unsecured LGD |
| `max_lifetime_years` | `10` | Cap on remaining life for lifetime PD |

---

## PD Model Validation (61,503 held-out loans)

| Model | ROC-AUC | Gini | KS | Brier | ECE | Mean PD |
|---|---:|---:|---:|---:|---:|---:|
| WoE Scorecard (origination) | 0.7484 | 0.4969 | 0.3712 | 0.06850 | 0.00255 | 8.04% |
| WoE Scorecard (behavioural) | 0.7592 | 0.5183 | 0.3897 | 0.06786 | **0.00202** | 8.05% |
| **LightGBM + Isotonic (behavioural)** | **0.7792** | **0.5583** | **0.4161** | **0.06635** | 0.00324 | 8.00% |

Scorecard points distribution is stable between train and test (**PSI = 0.0002**, alert level 0.10).

---

## Scorecard Rank-Ordering

| Points band | 462–530 | 530–544 | 544–554 | 554–562 | 562–570 | 570–578 | 578–585 | 585–594 | 594–605 | 605–667 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default rate** | **26.9%** | 15.4% | 10.5% | 8.2% | 5.7% | 4.6% | 3.6% | 2.6% | 2.0% | **1.3%** |

---

## IFRS 9 Staging, ECL & IRB Capital

| Stage | Loans | Share | Observed Default Rate | Mean 12m PD | Exposure (M) | ECL (M) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 | 58,393 | 94.94% | 7.60% | 7.51% | 34,611.9 | 1,088.0 | 3.14% |
| **Stage 2** | 2,907 | 4.73% | **17.41%** | 17.50% | 2,039.0 | 252.9 | 12.40% |
| Stage 3 | 203 | 0.33% | 11.82% | 11.71% | 114.1 | 51.3 | 45.00% |

- **Portfolio ECL**: `1,237.8M` if every loan used 12-month ECL vs **`1,392.2M` staged (+12.5%)**.
- **Basel IRB 'other retail'** on performing loans: capital `2,006.4M`, RWA `25,079.5M`.
- Amounts are in Home Credit's undisclosed local currency (millions). Lifetime PD assumes a flat annual hazard over the implied tenor.

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard**: [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/crdpd_pd_scorecard_ifrs9_study.ipynb`](notebooks/crdpd_pd_scorecard_ifrs9_study.ipynb)

<div align="center">
  <img src="images/crdpd_roc_calibration.png" alt="ROC and calibration" width="95%"/>
  <br/>
  <sub>Figure 1: Held-out ROC curves and decile reliability diagram of the three PD models.</sub>
</div>
<br/>
<div align="center">
  <img src="images/crdpd_scorecard_bands_iv.png" alt="Scorecard bands and IV" width="95%"/>
  <br/>
  <sub>Figure 2: Default rate per scorecard points decile (26.9% → 1.3%) and the 15 strongest Information Values.</sub>
</div>
<br/>
<div align="center">
  <img src="images/crdpd_ifrs9_staging_ecl.png" alt="IFRS 9 staging" width="95%"/>
  <br/>
  <sub>Figure 3: Stage shares, observed default rate vs ECL coverage, and the +12.5% ECL impact of staging.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# Accept the competition rules on kaggle.com first, then:
kaggle competitions download -c home-credit-default-risk -f application_train.csv   # also bureau, previous_application, installments_payments
.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

---

## Scientific Conclusion

1. **Explainability costs four Gini points.** The behavioural WoE scorecard reaches Gini `0.518` against `0.558` for calibrated LightGBM, rank-orders default rates monotonically from 26.9% to 1.3% across points deciles, and is the best-calibrated model (ECE `0.0020`).
2. **Behavioural data adds less than expected.** Moving from the origination scorecard to the behavioural one adds only `+2.1` Gini points: external scores (`ext_source_*`) carry most of the signal, and bureau / repayment features mainly sharpen the tails.
3. **IFRS 9 staging works as an early-warning layer.** The SICR rule puts 4.7% of loans in Stage 2, where the observed default rate is **2.3 times** that of Stage 1, and lifetime measurement raises portfolio ECL by **12.5%**.
4. **An external 90-DPD flag is a poor impairment trigger.** Loans with >90 days overdue at another lender default only 11.8% of the time on their Home Credit loan, below Stage 2; booking them at PD = 1 over-provisions them about eightfold (45% coverage vs ~5.3% expected loss). Stage 3 should rest on the lender's own delinquency.

Limitations: no application date (stratified rather than out-of-time split), origination PD is a proxy built from application-time data, and LGD / lifetime hazard are regulatory assumptions rather than estimated.
