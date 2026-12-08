# Heat-Kernel Structure of the Volume-Free Hodge Supertrace: Degenerate Quadratic Form Factors, Vanishing On-Shell W^3, and Bel-Robinson a_4

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24953107.svg)](https://doi.org/10.5281/zenodo.24953107)

Standalone 7-page preprint, figure generation script, and self-contained 67-check verification suite for the volume-free Hodge supertrace spectral action.

- **Preprint PDF:** [`main.pdf`](main.pdf)
- **Zenodo Archive (v1.0.0):** [10.5281/zenodo.24953107](https://zenodo.org/records/24953107) (Concept DOI: `10.5281/zenodo.24953106`)

## Reproducibility

Run the standalone verification check:

```bash
python3 -B -W error verify_letter.py
```

To rebuild the PDF from LaTeX source:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## License

Code and scripts are released under the [MIT License](LICENSE). The manuscript (`main.tex`, `main.pdf`) is distributed under CC-BY-4.0 (matching the Zenodo record).
