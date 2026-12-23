# Sheet 5: Study-time statistics

Run: `python3 study_stats.py` (needs NumPy). Actual output is in `output.txt`.

## Data (sample values, not real measurements)
- Hours: 2, 3, 4, 5, 6, 7, 8, 9
- Scores: 50, 55, 61, 64, 70, 74, 79, 85

## Results
| Measure | Value |
|---|---|
| Mean / median hours | 5.5 / 5.5 |
| Population / sample variance | 5.25 / 6.0 |
| Population / sample std | 2.2913 / 2.4495 |
| [1,2,3] . [4,5,6] | 32 |
| Hours . scores | 3164 |
| Population / sample covariance | 25.625 / 29.2857 |
| Correlation | 0.9986 |

## Gradient descent (score = w*hours + b, MSE loss, start at 0)
| Input | Rate | Result after 1000 steps |
|---|---|---|
| Raw hours | 0.01 | loss 1.044, still converging |
| Raw hours | 0.1 | diverged at step 6 |
| Standardised hours | 0.01 | loss 0.3631 |
| Standardised hours | 0.1 | loss 0.3631, reached much sooner |

## Observation
With raw hours, rate 0.1 is too large: each update overshoots the minimum, so the loss grows.
Rate 0.01 is stable but slow, mainly in learning the intercept. Standardising the hours
(mean 0, std 1) makes both rates stable, so the safe learning rate depends on input scale.

Sample variance divides by n-1 (7) and population variance by n (8).
Correlation close to 1 shows a strong linear relationship, not that studying caused the scores.
