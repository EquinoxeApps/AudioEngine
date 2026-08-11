#!/usr/bin/env python3
"""Closed-loop verification entry point.

Equivalent to `python app.py --verify ...`: renders a 300 s test file for the
selected target (legacy config, --preset, --match, or parametric --slope
options), runs the noise-analysis tool on it, prints the measured-vs-target
table, and applies a stored spectral correction pass if needed.

Examples:
    python verify.py --noise pink --adult
    python verify.py --preset pink_deep
    python verify.py --match C:\\path\\to\\analysis.json --match-index 3
"""

import os
import runpy
import sys

if __name__ == '__main__':
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')
    sys.argv = [app_path, '--verify'] + sys.argv[1:]
    runpy.run_path(app_path, run_name='__main__')
