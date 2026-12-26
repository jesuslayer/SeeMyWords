# Credits

Thank you to the Deaf signers, researchers and developers whose work makes this possible. Their listing here does **not** mean that they support or checked this project.

## Data

| What | Who | Licence | Source |
|---|---|---|---|
| PopSign ASL v2.1 (the only data used to train and test the current model) | Georgia Institute of Technology and the Deaf Professional Arts Network (DPAN) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [Dataset page](https://signdata.cc.gatech.edu/view/datasets/popsign_v2_1/index.html) |
| Google - Isolated Sign Language Recognition (earlier versions only, not used by the current model) | Data from DPAN and Georgia Tech. Competition hosted on Kaggle | CC BY 4.0, plus the [competition rules](https://www.kaggle.com/competitions/asl-signs/rules) | [Data card](https://www.kaggle.com/competitions/asl-signs/overview/data-card) |

Changes we made: we extracted MediaPipe landmarks from videos, cut them into single signs, and trained small models with them. No video from these datasets is in this repository.

Citations:

- Starner, T., Forbes, S., So, M., et al. *PopSign ASL v1.0: An Isolated American Sign Language Dataset Collected via Smartphones.* NeurIPS 2023 Datasets and Benchmarks. (The paper that the v2.1 dataset page lists.)
- Ashley Chow, Glenn Cameron, Mark Sherwood, Phil Culliton, Sam Sepah, Sohier Dane, and Thad Starner. *Google - Isolated Sign Language Recognition.* https://www.kaggle.com/competitions/asl-signs, 2023. Kaggle.

## Models

- Current model `unificado.onnx`: trained by this project on PopSign ASL v2.1 only. Weights under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Earlier versions only

Not used by the current model and not included here. Optional code to load it remains in `reconocedor.py`.

- 1st place solution by **Hoyeol Sohn (hoyso48)**, [GitHub](https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution), MIT License (text in [NOTICE](NOTICE)).
- TFLite file: [sign/kaggle-asl-signs-1st-place](https://huggingface.co/sign/kaggle-asl-signs-1st-place) on Hugging Face, marked MIT.

## Software

Installed with `pip`. Not copied into this repository.

| Package | Licence (as written in the package) |
|---|---|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 |
| [OpenCV (opencv-contrib-python)](https://github.com/opencv/opencv-python) | Apache-2.0 (its wheels include other libraries with their own licences) |
| [NumPy](https://numpy.org) | BSD |
| [Pillow](https://python-pillow.org) | MIT-CMU |
| [protobuf](https://github.com/protocolbuffers/protobuf) | BSD-3-Clause |
| [LiteRT (ai-edge-litert)](https://github.com/google-ai-edge/LiteRT) | Apache-2.0 |
| [Kaggle API](https://github.com/Kaggle/kaggle-api) | Apache-2.0 |
| [pandas](https://pandas.pydata.org) | BSD-3-Clause |
| [PyArrow](https://arrow.apache.org) | Apache-2.0 |
| [six](https://github.com/benjaminp/six) | MIT |
| [PyTorch](https://pytorch.org) | BSD-3-Clause |
| [ONNX](https://onnx.ai) | Apache-2.0 |
| [ONNX Runtime](https://onnxruntime.ai) | MIT |

The face mask is a simple original drawing made for this project.
