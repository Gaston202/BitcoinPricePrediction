"""Settings for the whole test suite."""

import os

# Never hit the network from the test suite: dashboard.app reads this at import time, and any test file may be
# the first to import it.
os.environ["BTC_SYNC"] = "0"
