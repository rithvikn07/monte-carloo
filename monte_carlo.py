import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

ticker = "AAPL"

# downloads the stock data using the public yfinance library
data = yf.download(ticker, start="2022-01-01", end="2024-01-01", auto_adjust=True)

# only uses the closing price for the simulation
prices = data["Close"]

if hasattr(prices, "columns"):
    prices = prices[ticker]

returns = prices.pct_change().dropna()

mu = returns.mean()
sigma = returns.std()

num_simulations = 1000
num_days = 252
last_price = prices.iloc[-1]

simulated_prices = np.zeros((num_days, num_simulations))

for i in range(num_simulations):
    price = last_price
    for day in range(num_days):
        daily_return = np.random.normal(mu, sigma)
        price = price * (1 + daily_return)
        simulated_prices[day, i] = price

plt.figure(figsize=(10, 6))
plt.plot(simulated_prices, linewidth=0.8, alpha=0.7)
plt.title("Monte Carlo Simulation of AAPL Stock Prices")
plt.xlabel("Days")
plt.ylabel("Price")
plt.show()

final_prices = simulated_prices[-1]

expected_price = final_prices.mean()
worst_case = np.percentile(final_prices, 5)

print(f"Expected Price: {expected_price:.2f}")
print(f"5% Worst-Case Price: {worst_case:.2f}")