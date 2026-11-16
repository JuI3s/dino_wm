PYTHON ?= python3
LATEX ?= pdflatex
REPORT = dino_wm_course_project

.PHONY: all figures clean
all: $(REPORT).pdf

$(REPORT).pdf: $(REPORT).tex $(wildcard figures/*.pdf) Makefile
	mkdir -p build
	$(LATEX) -interaction=nonstopmode -halt-on-error -output-directory build $(REPORT).tex > build/latex.log
	$(LATEX) -interaction=nonstopmode -halt-on-error -output-directory build $(REPORT).tex > build/latex.log
	cp build/$(REPORT).pdf $(REPORT).pdf

figures:
	cd .. && $(PYTHON) -m benchmarks.plot_report --column --output-dir report/figures
	cd .. && $(PYTHON) -m benchmarks.plot_lookahead --output-dir report/figures
	cd .. && $(PYTHON) -m benchmarks.plot_compute_budget --output-dir report/figures
	cd .. && $(PYTHON) -m benchmarks.plot_planning_diagnostics --output-dir report/figures

clean:
	rm -rf build
