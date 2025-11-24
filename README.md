**2025 VLP Challenge Entry**

**Prerequisites**

Step 0. Download and install Miniconda from the official website.

Step 1. Create a conda environment and activate it.

`conda create --name openmmlab python=3.8 -y`
`conda activate openmmlab`

Step 2. Install PyTorch following official instructions, e.g.

On GPU platforms：

`conda install pytorch torchvision -c pytorch`

On CPU platforms:

`conda install pytorch torchvision cpuonly -c pytorch`

**Installation**

Step 0. Install MMCV using MIM.

```python

pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
```

Step 1. Install MMSegmentation.

`pip install "mmsegmentation>=1.0.0"`

**run**

You can add the paths of the dataset and model configuration files by yourself.

Run the train.py File
