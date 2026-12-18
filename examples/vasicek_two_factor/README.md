# Vasicek two-factor example

`main.py` simulates the real and nominal interest rate with the two-factor Vasicek model, plots them, and prices a zero-coupon bond by Monte Carlo.

Run it from the root of the repository, after installing the package with `pip install -e ".[plot]"` (the plot needs matplotlib):

```bash
python examples/vasicek_two_factor/main.py
```

The model is explained on the [Vasicek two-factor](../../docs/models/vasicek_two_factor.md) page of the documentation.
