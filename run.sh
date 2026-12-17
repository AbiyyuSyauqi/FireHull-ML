#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1
python -m pip install -r requirements.txt && python -m streamlit run app.py
