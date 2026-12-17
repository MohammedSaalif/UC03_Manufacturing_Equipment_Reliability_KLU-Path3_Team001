#!/bin/bash
set -eu
cd "$(dirname "$0")"
if command -v python3.12 >/dev/null; then py=python3.12; else py=python3; fi
if [ ! -x .demo-env/bin/python ]; then
    "$py" -m venv .demo-env
fi
if ! .demo-env/bin/python -c 'import pandas,numpy,pyarrow,streamlit,plotly' 2>/dev/null; then
    .demo-env/bin/python -m pip install -r Dashboard/requirements.txt
fi
exec .demo-env/bin/python -m streamlit run Dashboard/app.py --server.address localhost --server.headless false --browser.gatherUsageStats false
