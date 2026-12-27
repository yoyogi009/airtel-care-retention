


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