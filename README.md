# MLSI-PINN

MLSI-PINN uses a physics-informed neural network to infer solar atmospheric parameters from Hα and Ca II 8542 Å spectra. A multilayer radiative transfer model reconstructs the line profiles from these parameters.

## Ca II 8542 Å example

Run the pretrained model on the [sample FISS observations](examples/data/).

```bash
python -m pip install -r requirements.txt
python infer.py --synthesize
```

The model saves the parameter maps and reconstructed spectra to `outputs/inference.fits.gz`.

## Citation

Zhang, Z., Li, Q., Yurchyshyn, V. B., Khaleghi, A., Yi, K., Wang, H., Cao, W., & Shen, B. (2026). [Physics-informed Neural Networks for Fast Multilayer Spectral Inversion of Hα 6562.8 Å and Ca II 8542.1 Å Spectra](https://doi.org/10.3847/1538-4365/aeb944). *The Astrophysical Journal Supplement Series* (ApJS), **287**, 59.

<details>
<summary>BibTeX</summary>

```bibtex
@article{zhang2026mlsipinn,
  author  = {Zhang, Ziyang and Li, Qin and Yurchyshyn, Vasyl B. and
             Khaleghi, Artin and Yi, Kangwoo and Wang, Haimin and
             Cao, Wenda and Shen, Bo},
  title   = {Physics-informed Neural Networks for Fast Multilayer Spectral
             Inversion of {H$\alpha$} 6562.8~{\AA} and {Ca II} 8542.1~{\AA} Spectra},
  journal = {The Astrophysical Journal Supplement Series},
  year    = {2026},
  volume  = {287},
  pages   = {59},
  doi     = {10.3847/1538-4365/aeb944}
}
```

</details>

## License and credits

[BSD 2-Clause License](LICENSE) · [FISSPy attribution](THIRD_PARTY_NOTICES.txt)
