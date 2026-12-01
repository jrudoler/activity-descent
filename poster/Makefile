.PHONY: all preview clean
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build -jobname=neurreps-2026-poster main.tex
	cp build/neurreps-2026-poster.pdf neurreps-2026-poster.pdf
preview: all
	pdftoppm -scale-to 2200 -singlefile -png neurreps-2026-poster.pdf build/preview
clean:
	latexmk -C -outdir=build -jobname=neurreps-2026-poster main.tex
