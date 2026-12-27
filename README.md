


A.1. 
- The 30 exact duplicates and 20 stale duplicates could overrepresent certain subscribers and bias model predictions.
- The 90 missing tenure values could distort the relationship between customer loyalty and churn.
- The 60 missing monthly charges could weaken the model's ability to identify pricing-related churn patterns

A.2.
- Plan-wise median was selected because it achieved the lowest MAE of INR 50.25, compared with INR 194.38 for global mean and INR 187.15 for global median.
- Choosing global mean or global median would increase the average imputation error by INR 144.13 or INR 136.90 per subscriber, respectively.
- Global median could be preferable when individual plans have too few valid observations to estimate a reliable plan-wise median.

B.1.
I would choose DuckDB for nightly processing of 100 million rows because of its columnar execution and parallel processing capabilities. Pandas was fastest for Q07 (0.003827 seconds), while DuckDB was fastest for Q08 (0.008723 seconds). However, small-dataset benchmarks do not guarantee similar performance at scale.
UNION ALL returns 1,501 records, whereas UNION returns 1,261 unique subscribers by removing 240 overlaps. UNION is suitable for counting unique customers, while UNION ALL preserves category memberships.

B.2. 
Constraint	Mistake prevented and downstream impact
Foreign key — Plan	Prevents invalid plans and missing plan features.
Primary key	Prevents duplicate subscribers and inflated customer counts.
Unique phone	Prevents duplicate contact records and repeated outreach.
NOT NULL name	Prevents incomplete customer records and identification issues.
Foreign key — Subscriber	Prevents orphan tickets and inaccurate support statistics.

C-1. Hypothesis testing
Test	H0	H1	Test justification	Business conclusion
T1	Mean = 24 hours	Mean ≠ 24 hours	One-sample t-test against a fixed target	Average resolution time of 26.07 hours exceeds the 24-hour target.
T2	Weekday and weekend means are equal	Means differ	Independent two-sample t-test	No significant difference between weekday and weekend resolution times (p = 0.1799).
T3	Mean before-after difference = 0	Difference ≠ 0	Paired t-test on the same agents	Agents' resolution times significantly improved after the intervention.
T4	All four city means are equal	At least one differs	ANOVA compares more than two means	Resolution performance differs significantly across metro cities.
T5	City and channel are independent	City and channel are associated	Chi-square test compares categorical counts	Support channel preferences differ significantly by city.

C-2. Type I error and power trade-off
Sample size	Type I error	Power at 28 hours	Type II error
40	6.85%	26.00%	74.00%
160	5.55%	89.15%	10.85%
Increasing the sample size from 40 to 160 improves statistical power by 63.15 percentage points but requires reviewing 120 additional tickets per study. The larger sample is preferable when missing a genuine service delay is costly.

C-3. Chart selection
Chart	Audience	Message	Justification
Bar chart	Regional care managers	Hyderabad has the highest metro mean resolution time at 30.12 hours.	Bars clearly compare city averages.
Histogram	Operations managers	Resolution times are positively skewed, with skewness of 2.06.	A histogram reveals distribution shape and unusually slow tickets.
Correlation heatmap	Data science team	Insert the strongest correlation and its coefficient from your generated chart title.	A heatmap reveals relationships between multiple numerical variables.

Chart	Audience	Key finding	Why this chart?
Bar chart	Regional care managers	Hyderabad has the highest average resolution time of 30.12 hours among the four metro cities.	Enables easy comparison of city averages.
Histogram	Operations managers	Resolution time is positively skewed, with skewness of 2.06.	Reveals distribution shape and unusually slow tickets.
Correlation heatmap	Data science team	retention_offer_declined and churned have the strongest correlation of 0.82.	Identifies strong relationships and potential data leakage.

C-4. Outlier detection trade-off
The 1.5* IQR rule is a balanced choice for manual review, flagging 160 tickets. The stricter 3* IQR rule flags only 34 tickets, potentially missing 126 problematic cases flagged by the chosen rule. The looser 1* IQR rule flags 254 tickets, increasing the review workload by 94 tickets. The IQR method is preferable to the z-score method for this skewed distribution.

D-1. Data leakage
- retention_offer_declined (AUC 0.9233) and cancellation_reason (AUC 1.000) are leakage features because they are recorded during the cancellation process and are unavailable at the intended prediction time.
- Including these features artificially increases test AUC from 0.8602 to 1.000.
- A production point-in-time feature availability check would prevent such leakage by ensuring every feature is available before prediction.

D-2. Model selection trade-off
Model	CV AUC	AUC mean ± 2 SD range	Training accuracy	CV accuracy	Mean fit time
Logistic regression	0.8783	0.8225–0.9340	90.24%	89.84%	0.0059 s
Random forest (100)	0.8509	0.7753–0.9266	99.99%	89.06%	0.1171 s
Gradient boosting (0.1)	0.8699	0.8240–0.9159	94.37%	89.37%	0.1260 s
Choice: Logistic regression, because it has the highest mean CV AUC, fastest training among these three models, interpretable coefficients and a small training-validation accuracy gap.

Reject random forest because of its overfitting and gradient boosting because of its higher computational cost and slightly lower mean AUC. The AUC ranges overlap, so superiority is not statistically established. Logistic regression sacrifices the ability to capture complex nonlinear relationships automatically.

Source: outputs/model_comparison.csv.

D-3. Class imbalance trade-off
Strategy	Accuracy	Precision	Recall	F1
No correction	88.49%	65.71%	34.85%	0.4554
Class-weight balanced	79.08%	37.31%	75.76%	0.5000
SMOTE	79.29%	37.40%	74.24%	0.4975
For a recall-focused retention call list, class-weight balancing is preferable at the default 0.5 threshold because it increases recall by 40.91 percentage points over the uncorrected model.

However, accuracy decreases by 9.41 percentage points and precision decreases by 28.40 percentage points, resulting in more unnecessary calls. For financially optimized outreach, use the plain logistic regression with the threshold selected in D-4.

Source: outputs/imbalance_comparison.csv.

D-4. Financial threshold trade-off
Metric	Net-value optimal	F1 optimal
Threshold	0.30	0.25
True positives	37	40
False positives	33	41
False negatives	29	26
Total calls	70	81
Net value	INR 27,160	INR 26,700
Choosing the F1-optimal threshold instead of the financial threshold loses INR 460 and requires 11 additional calls.

When contact cost doubles from INR 500 to INR 1,000, the optimal threshold moves to 0.70, generating INR 8,880 in net value. Since 0.70 is the upper limit of the tested grid, a higher threshold could potentially perform better.
Source: outputs/threshold_table.csv and outputs/chosen_threshold.json.

D-5. Business actions from coefficients
Feature	Coefficient	Business action
usage_change_pct	-0.9399	Proactively contact subscribers whose data usage is declining.
monthly_charges_inr	+0.8951	Review affordable plan alternatives and personalized retention offers for high-paying subscribers.
The coefficients represent associations with churn, not causal relationships. They do not prove that reducing charges or increasing usage will prevent churn.
Source: outputs/lr_coefficients.csv