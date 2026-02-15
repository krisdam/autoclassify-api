#!/usr/bin/env bash
# Render build script
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
