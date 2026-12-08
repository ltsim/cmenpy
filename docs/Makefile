# Makefile for the cmenpy Sphinx documentation.
#
# Run it from anywhere: `make -C docs serve` works, because every path below is
# resolved relative to this file's own directory.
#
# `dirhtml` is the deployed format: it reproduces the MkDocs URL layout, so the
# published paths (`/quickstart/`, `/api/classes/`, ...) keep resolving.

# Sources and output.
SOURCEDIR := $(dir $(lastword $(MAKEFILE_LIST)))
BUILDDIR := $(SOURCEDIR)_build
OUTDIR := $(BUILDDIR)/dirhtml

SPHINXOPTS ?=

# Tools: prefer the repository virtualenv, fall back to whatever is on PATH.
VENV := $(SOURCEDIR)../.venv/bin
SPHINXBUILD ?= $(if $(wildcard $(VENV)/sphinx-build),$(VENV)/sphinx-build,sphinx-build)
SPHINXAUTOBUILD ?= $(if $(wildcard $(VENV)/sphinx-autobuild),$(VENV)/sphinx-autobuild,sphinx-autobuild)
PYTHON ?= $(if $(wildcard $(VENV)/python),$(VENV)/python,python3)

# Local preview server: make serve SERVEHOST=0.0.0.0 SERVEPORT=9000
SERVEHOST ?= 127.0.0.1
SERVEPORT ?= 8000

.PHONY: all dirhtml serve live latex latexpdf linkcheck clean help

all: dirhtml

help:
	@echo "cmenpy documentation"
	@echo
	@echo "  make dirhtml     build the site into _build/dirhtml/ (the deployed format)"
	@echo "  make serve       build, then mount it on http://$(SERVEHOST):$(SERVEPORT)/"
	@echo "  make live        serve and auto-rebuild on save (sphinx-autobuild)"
	@echo "  make latex       write the LaTeX sources into _build/latex/"
	@echo "  make latexpdf    build _build/latex/cmenpy.pdf (needs XeLaTeX, latexmk)"
	@echo "  make linkcheck   report broken internal and external links"
	@echo "  make clean       remove _build/"
	@echo
	@echo "  Server knobs: make serve SERVEPORT=9000 SERVEHOST=0.0.0.0"
	@echo "  Extra options: make dirhtml SPHINXOPTS=-W"

dirhtml:
	@$(SPHINXBUILD) -b dirhtml "$(SOURCEDIR)" "$(OUTDIR)" $(SPHINXOPTS)

# Build, then mount the result on a local HTTP server.
serve: dirhtml
	@echo "Serving $(OUTDIR)/ on http://$(SERVEHOST):$(SERVEPORT)/ - Ctrl-C to stop"
	@$(PYTHON) -m http.server "$(SERVEPORT)" --bind "$(SERVEHOST)" --directory "$(OUTDIR)"

# Edit loop: rebuilds and reloads the browser on every saved change, including
# docstring edits in the package.
live:
	@$(SPHINXAUTOBUILD) "$(SOURCEDIR)" "$(OUTDIR)" -b dirhtml \
		--host "$(SERVEHOST)" --port "$(SERVEPORT)" \
		--watch "$(SOURCEDIR)../cmenpy" --re-ignore '__pycache__' \
		--ignore "$(BUILDDIR)" $(SPHINXOPTS)

latex:
	@$(SPHINXBUILD) -M latex "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS)

latexpdf:
	@$(SPHINXBUILD) -M latexpdf "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS)

linkcheck:
	@$(SPHINXBUILD) -b linkcheck "$(SOURCEDIR)" "$(BUILDDIR)/linkcheck" $(SPHINXOPTS)

clean:
	@rm -rf "$(BUILDDIR)"
