import numpy as np

# Sample data (replace with your own readings)
hours = np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
scores = np.array([50, 55, 61, 64, 70, 74, 79, 85], dtype=float)

print("Mean:", hours.mean())
print("Median:", np.median(hours))
print("Population variance:", hours.var())
print("Sample variance:", round(hours.var(ddof=1), 4))
print("Population std:", round(hours.std(), 4))
print("Sample std:", round(hours.std(ddof=1), 4))

a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
print("\nSmall dot product:", a @ b)
print("Hours . scores:", hours @ scores)
print("Population covariance:", round(np.cov(hours, scores, ddof=0)[0, 1], 4))
print("Sample covariance:", round(np.cov(hours, scores)[0, 1], 4))
print("Correlation:", round(np.corrcoef(hours, scores)[0, 1], 4))

def gradient_descent(x, y, lr, steps=1000):
    """Fit y = w*x + b by minimising mean squared error."""
    w = b = 0.0
    for step in range(steps + 1):
        error = w * x + b - y
        loss = np.mean(error ** 2)
        if step in (0, 1, 5, 10, 100, 1000):
            print(f"  step {step:4d}  loss {loss:.4g}")
        if not np.isfinite(loss) or loss > 1e12:
            print(f"  diverged at step {step}")
            return
        w -= lr * 2 * np.mean(error * x)
        b -= lr * 2 * np.mean(error)
    print(f"  final w={w:.4f}, b={b:.4f}")

for label, x in (("raw hours", hours),
                 ("standardised hours", (hours - hours.mean()) / hours.std())):
    for lr in (0.01, 0.1):
        print(f"\n{label}, learning rate {lr}")
        gradient_descent(x, scores, lr)
