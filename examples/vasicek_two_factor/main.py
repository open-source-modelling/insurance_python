from insurance_python import ZeroCouponBond, simulate_vasicek_two_factor

import matplotlib.pyplot as plt

# Real rate and inflation of 1% and 2% today, reverting to 1.5% and 2.5%. The model parameters have no defaults,
# so they are all given here and shared by the simulation and the bond price below
params = dict(
    r0_real=0.01, r0_inflation=0.02,       # starting real rate and inflation
    a_real=0.5, a_inflation=1.0,           # mean reversion speeds
    b_real=0.015, b_inflation=0.025,       # long-term means
    sigma_real=0.01, sigma_inflation=0.01, # volatilities, about 1 percentage point a year
    rho=0.3,                               # correlation of the two Brownian motions
)

interest_rate_simulation = simulate_vasicek_two_factor(**params, T=30, dt=0.1)

print(interest_rate_simulation)

interest_rate_simulation.plot(figsize = (15,9), grid = True)
plt.legend()
plt.show()

# Price of a zero coupon bond maturing in 1 year, with the same parameters
zero_coupon_bond = ZeroCouponBond(1)
price = zero_coupon_bond.price(**params, T=1, dt=0.1, n_scenarios=1000)
print(price)
