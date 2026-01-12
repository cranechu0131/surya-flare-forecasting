# Makefile for solar flare forecasting

.PHONY: help install test clean train evaluate download

help:
	@echo "Available commands:"
	@echo "  make install     - Install dependencies"
	@echo "  make download    - Download sample data"
	@echo "  make train       - Train model"
	@echo "  make evaluate    - Evaluate model"
	@echo "  make test        - Run tests"
	@echo "  make clean       - Clean up temporary files"

install:
	pip install -r requirements.txt

download:
	python scripts/download_data.py --year 2020 --cadence 12

train:
	python scripts/train.py --config config.yaml

evaluate:
	python scripts/evaluate.py --checkpoint checkpoints/best.pth

test:
	pytest tests/

clean:
	rm -rf __pycache__ *.pyc *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
