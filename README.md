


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