"""CMB B-mode Fisher forecasts, from telescope design to sigma(r).

Importing the package enables 64-bit JAX for the whole process.
"""

# The derivatives of the foreground SEDs lose precision in float32 and become NaN.
import jax

jax.config.update("jax_enable_x64", True)
