# Label-free-AI-driven-Organoid-Viability-Estimation-and-Drug-Evaluation
A label-free, AI-driven DST framework that, for the first time, enables dynamic, quantitative viability estimation and multi-indicator pharmacodynamic profiling of organoids solely from brightfield microscopy images.
## Requirements
python (3.8.20)

pandas (2.0.3) 

numpy  (1.24.4)

pytorch  (2.1.2)

pytorch-cuda  (11.8)

scikit-learn  (1.3.0)

matplotlib  (3.7.2)

timm  (1.0.11)
## Installation
All packages can be installed via pip (https://pypi.org/project/pip/)
e.g. pip install pandas;
codna install pandas
## Viability estimation
### Inference
Run python detect.py to load the pretrained model and perform viability estimation on sample organoid images located in basedata/test.
### Training
Run python main.py to load a custom dataset for model training.
Refer to the image naming format in basedata/train as an example of the required data structure.

The original whole-image segmentation code is available at:
https://github.com/jono-m/OrganoID

Improved patch-based segmentation code is available upon request from the authors.

The pretrained model for image encoding based on ConvNeXt can be found at:
https://github.com/facebookresearch/ConvNeXt
