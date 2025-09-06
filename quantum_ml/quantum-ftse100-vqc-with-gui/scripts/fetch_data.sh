#!/usr/bin/env bash
python -m src.main download --ticker ^FTSE --start 2010-01-01
python -m src.main featurize --horizon 5
