# Deepfake detection under generator shift

Does tuning a CNN on CIFAKE improve performance on a different generator? Roaa Raafat and Mariam Zakary compared optimization methods, spatial feature masks and explanations. Roaa implemented metaheuristic searches and optimized Grad-CAM, LIME and SHAP explanations.

## Results

The [report](https://roaa-838.github.io/assets/Deepfake_Optimization_and_Explainability.pdf#page=4) compares three training seeds on a clean 1,000-image holdout. Mean accuracy was **86.77%** for the default CNN, **87.73%** for random search and **88.13%** for simulated annealing.

Transfer to BigGAN yielded **47.50% balanced accuracy**. The small clean-set advantage does not establish cross-generator robustness. Explanation comparisons also depend on the perturbation and masking protocol.

[Robustness figures and Grad-CAM comparisons](https://roaa-838.github.io/case-studies/deepfake.html) · [Combined notebook](Final_project_nature_%28Main_Notebook%29_combined_V2.ipynb)

## Inspect the work

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open the notebook to inspect its stored search histories. Use the report tables for matched-budget and three-seed comparisons. The notebook and paper describe distinct runs. Before retraining, obtain [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images), check usage terms, preserve the deduplication and split procedure, and record seeds and checkpoints.

Run `python -m unittest discover -s tests` to check the saved notebook outputs without training.

## Attribution

No code license is specified. Contact the authors before reuse. External datasets, model weights and third-party software retain their own terms.
