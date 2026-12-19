# The ML Pipeline in Code

A practical guide to the machine learning pipeline, written as runnable code.
It covers data, splitting, preprocessing, models, evaluation, calibration, tuning, PyTorch, Hugging Face, export and LLM serving.

**Read it:** [ML-Pipeline-in-Code.pdf](ML-Pipeline-in-Code.pdf) (40 pages, A5, phone friendly).
The source is [guide.md](guide.md).

## Contents

0. How to read any ML code
1. Data and shapes
2. Splitting the data
3. Preprocessing: missing values, scaling, categories, pipelines, imbalance, text
4. Models: which one, and why
5. Evaluation: metrics, cross-validation, bootstrap, learning curves, error analysis
6. Probabilities, calibration and thresholds
7. Hyperparameter tuning
8. Deep learning with PyTorch
9. Text with pretrained transformers
10. Understanding the model
11. Saving, exporting and serving small models
12. Serving large language models
13. Tracking experiments
14. Cheat sheets and a reading list map

## Run the code

All code uses one small example dataset. Blocks marked `# not run here` need a GPU or extra installs.

```bash
pip install numpy pandas scikit-learn matplotlib torch transformers onnx onnxruntime
python test_blocks.py    # runs every runnable block in order
```

## Build the PDF

Needs pandoc and a Chromium-based browser.

```bash
./build.sh
```
