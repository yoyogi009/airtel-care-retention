


A.1. 
- The 30 exact duplicates and 20 stale duplicates could overrepresent certain subscribers and bias model predictions.
- The 90 missing tenure values could distort the relationship between customer loyalty and churn.
- The 60 missing monthly charges could weaken the model's ability to identify pricing-related churn patterns

A.2.
- Plan-wise median was selected because it achieved the lowest MAE of INR 50.25, compared with INR 194.38 for global mean and INR 187.15 for global median.
- Choosing global mean or global median would increase the average imputation error by INR 144.13 or INR 136.90 per subscriber, respectively.
- Global median could be preferable when individual plans have too few valid observations to estimate a reliable plan-wise median.