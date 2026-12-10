# Fraud model on real labels (Kaggle, CC0)

Dataset: 15420 claims, 29 features, fraud rate 6.0%. Split: train 1994-1995 (9069 rows, threshold chosen on 2268 validation rows); test 1996 (4083 rows, 213 frauds). Baseline (flag everything): precision 0.052.

Temporal test (1996, threshold fixed on 1994-95 validation). Last column: ROC-AUC with a random stratified 5-fold split (all years) — the setting usually reported for this dataset; the temporal test is harder and more realistic.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Flagged | TP | FP | FN | TN | Random 5-fold ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.739 | 0.096 | 0.083 | 0.239 | 0.124 | 15.0% | 51 | 561 | 162 | 3309 | 0.805 ± 0.008 |
| gradient_boosting | 0.763 | 0.142 | 0.104 | 0.582 | 0.177 | 29.1% | 124 | 1063 | 89 | 2807 | 0.819 ± 0.002 |

Top features (logistic_regression, permutation importance on PR-AUC): Fault (0.0144), BasePolicy (0.0101), AddressChange_Claim (0.0046), PolicyType (0.004), Age (0.0022), MonthClaimed (0.0018), AgeOfVehicle (0.0017), Make (0.0013)

Top features (gradient_boosting, permutation importance on PR-AUC): Fault (0.0674), AddressChange_Claim (0.0456), BasePolicy (0.0395), Age (0.0306), Deductible (0.0279), PolicyType (0.0041), AgeOfVehicle (0.0034), Make (0.0014)

## Without personal attributes (Sex, Age, AgeOfPolicyHolder, MaritalStatus)

Same models, same split and threshold rule, retrained without the personal attributes. Flag rate by sex = share of test claims flagged, with all columns vs without personal attributes (observed fraud rate by sex in the last column).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Random 5-fold ROC-AUC | Flag rate by sex: all columns | Flag rate by sex: without personal | Fraud rate by sex |
|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.736 | 0.095 | 0.089 | 0.385 | 0.144 | 0.803 ± 0.009 | Female 10.2% · Male 15.9% | Female 21.0% · Male 22.9% | Female 4.1% · Male 5.4% |
| gradient_boosting | 0.762 | 0.144 | 0.103 | 0.69 | 0.18 | 0.819 ± 0.004 | Female 21.9% · Male 30.4% | Female 30.4% · Male 35.7% | Female 4.1% · Male 5.4% |

## Red flags: observed fraud rate (all years)

| Column | Value | n | Fraud rate | Lift | VeriClaim signal |
|---|---|---|---|---|---|
| Days_Policy_Accident | 1 to 7 | 14 | 7.1% | 1.19 | early_claim / very_early_claim |
| Days_Policy_Accident | 15 to 30 | 49 | 6.1% | 1.02 | early_claim / very_early_claim |
| Days_Policy_Accident | 8 to 15 | 55 | 9.1% | 1.52 | early_claim / very_early_claim |
| Days_Policy_Accident | more than 30 | 15247 | 5.9% | 0.99 | early_claim / very_early_claim |
| Days_Policy_Accident | none | 55 | 16.4% | 2.73 | early_claim / very_early_claim |
| Days_Policy_Claim | 15 to 30 | 56 | 10.7% | 1.79 | early_claim |
| Days_Policy_Claim | 8 to 15 | 21 | 14.3% | 2.39 | early_claim |
| Days_Policy_Claim | more than 30 | 15342 | 6.0% | 1.0 | early_claim |
| Days_Policy_Claim | none | 1 | 0.0% | 0.0 | early_claim |
| AddressChange_Claim | 1 year | 170 | 6.5% | 1.08 | (not modelled) |
| AddressChange_Claim | 2 to 3 years | 291 | 17.5% | 2.93 | (not modelled) |
| AddressChange_Claim | 4 to 8 years | 631 | 5.2% | 0.87 | (not modelled) |
| AddressChange_Claim | no change | 14324 | 5.8% | 0.96 | (not modelled) |
| AddressChange_Claim | under 6 months | 4 | 75.0% | 12.53 | (not modelled) |
| Fault | Policy Holder | 11230 | 7.9% | 1.32 | (not modelled) |
| Fault | Third Party | 4190 | 0.9% | 0.15 | (not modelled) |
| BasePolicy | All Perils | 4449 | 10.2% | 1.7 | coverage (D3) |
| BasePolicy | Collision | 5962 | 7.3% | 1.22 | coverage (D3) |
| BasePolicy | Liability | 5009 | 0.7% | 0.12 | coverage (D3) |
| PoliceReportFiled | No | 14992 | 6.0% | 1.01 | (not modelled) |
| PoliceReportFiled | Yes | 428 | 3.7% | 0.62 | (not modelled) |

The model is a measurement, not a decision input: the synthetic claims do not carry these features, so VeriClaim keeps its rule-based, evidence-cited fraud score.
