"""Peptide-MHC presentation: what an allele is predicted to display.

This package is about **presentation**, which is a different question from the one
`portmanteau.tcr` answers. `tcr` is naming and vocabulary — whether two records mean the same
gene, allele or antigen. Here a peptide and an allele go in and a prediction comes out.

- **`netmhcpan`** — run class I netMHCpan and parse what it returns, loudly.

`netmhcpan` needs pandas, which is portmanteau's only base dependency, plus a netMHCpan
installation of your own: the binary is licensed separately and is not a Python dependency.
"""
