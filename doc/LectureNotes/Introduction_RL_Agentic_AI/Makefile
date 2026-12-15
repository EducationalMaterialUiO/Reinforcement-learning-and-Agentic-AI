PYTHON ?= python
.PHONY: slides check
slides:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
check:
	$(PYTHON) code/check_example.py
	$(PYTHON) code/check_package.py
