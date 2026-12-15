# Smith-Wilson examples

- `main.py` reproduces an example from EIOPA's Excel tool (Smith-Wilson Risk-Free Interest Rate Extrapolation Tool 27102015.xlsb): rates for maturities 1 to 20 years, extrapolated to 65 years.
- `Smith&Wilson_example.xlsx` is an Excel version of the calculation.

Run the script from the root of the repository, after installing the package with `pip install -e .`:

```bash
python examples/smith_wilson/main.py
```

The method is explained on the [Smith-Wilson](../../docs/models/smith_wilson.md) page of the documentation, and the calibration of alpha on [Calibrating alpha](../../docs/models/calibrate_alpha.md).
