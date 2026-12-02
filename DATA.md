# ROOT data and distribution plots

The [distribution notebook](notebooks/appendix/all_variable_distributions.ipynb) contains the sample definitions, the two main figures and the code used to fill the histograms. The complete plots cover [jets](analysis/outputs/all_variable_distributions_2026-12-02/figures/distributions_jet.pdf), [clusters](analysis/outputs/all_variable_distributions_2026-12-02/figures/distributions_cluster.pdf) and [cells](analysis/outputs/all_variable_distributions_2026-12-02/figures/distributions_cell.pdf). See the [file-level coverage table](analysis/outputs/all_variable_distributions_2026-12-02/files.csv) for the exact inputs.

## Download the ROOT files

The [dataset release](https://github.com/emrecan200273-png/bib-jet-tagging/releases/tag/dataset-2026-12-02) contains the 868 original ROOT files and all 70 offline collision exports. The two sets total about 40 GiB. Download the ZIP files and extract them into the same checkout. Every ZIP contains whole ROOT files and keeps their original relative paths. `SHA256SUMS` contains archive checksums. `root-manifest.csv` lists the size, SHA-256 checksum and ZIP for each ROOT file.

On Windows, run these commands from the root of your checkout if you have GitHub CLI installed.

```powershell
gh release download dataset-2026-12-02 --repo emrecan200273-png/bib-jet-tagging --pattern "ppp-root-*.zip" --pattern "SHA256SUMS" --pattern "root-manifest.csv" --dir ppp-download
Get-ChildItem ppp-download/ppp-root-*.zip | ForEach-Object { tar -xf $_.FullName }
```

The extracted paths start with `DataForEmre/` or `analysis/outputs/zmumu_export_20261127/exports/`. To rebuild the figures, follow the scan section in the notebook.
