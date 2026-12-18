from insurance_python import ZeroCouponBond, simulate_vasicek_two_factor

import matplotlib.pyplot as plt

interest_rate_simulation = simulate_vasicek_two_factor()

print(interest_rate_simulation)

interest_rate_simulation.plot(figsize = (15,9), grid = True)
plt.legend()
plt.show()

# Price of a zero coupon bond maturing in 1 year, with the default parameters of simulate_vasicek_two_factor
zero_coupon_bond = ZeroCouponBond(1)
price = zero_coupon_bond.price(r0 = [0.1, 0.1], a = [1.0, 1.0], b = [0.1, 0.1], sigma = [0.2, 0.2], rho = 0.5, T = 1, dt = 0.1, n_scenarios = 1000)
print(price)
