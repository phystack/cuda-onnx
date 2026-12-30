# Third-Party Software Notices

## Scope of the Repository License

The MIT License in [`LICENSE`](LICENSE) applies **only** to the Dockerfiles, build scripts, configuration files, and documentation authored by PhyStack Holding Limited in this repository.

Built container images published from this repository (`phygrid/cuda-onnx`) extend the CUDA base image and include third-party operating system packages, proprietary NVIDIA software components, and open-source libraries. Each third-party component remains governed by its own upstream license terms. By pulling, running, or redistributing images built from this repository, you agree to comply with the applicable third-party licenses listed below.

---

## Major Third-Party Components in Built Container Images

### ONNX & Computer Vision Layer (Added by This Repository)

| Component | License | Reference |
|-----------|---------|-----------|
| ONNX Runtime GPU (`onnxruntime-gpu`) | MIT License | https://github.com/microsoft/onnxruntime/blob/main/LICENSE |
| ONNX (`onnx`) | Apache-2.0 License | https://github.com/onnx/onnx/blob/main/LICENSE |
| OpenCV (`opencv-python-headless`) | Apache-2.0 License | https://github.com/opencv/opencv/blob/master/LICENSE |
| SciPy (`scipy`) | BSD-3-Clause License | https://github.com/scipy/scipy/blob/main/LICENSE.txt |
| Hugging Face Hub (`huggingface-hub`) | Apache-2.0 License | https://github.com/huggingface/huggingface_hub/blob/main/LICENSE |

### Inherited Base Image Components (`cuda-base`)

This image inherits from the CUDA base image (`phygrid/cuda-base:latest`), which includes the following third-party software governed by their respective upstream licenses:

| Component | License / Agreement | Reference |
|-----------|---------------------|-----------|
| NVIDIA NGC Base Images (`nvcr.io/nvidia/cuda`, `nvcr.io/nvidia/l4t-cuda`) | NVIDIA Deep Learning Container License | https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf |
| NVIDIA CUDA Toolkit, Runtime & Math Libraries | NVIDIA CUDA Toolkit End User License Agreement (EULA) | https://docs.nvidia.com/cuda/eula/index.html |
| NVIDIA cuDNN | NVIDIA cuDNN Software License Agreement (SLA) | https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html |
| NVIDIA TensorRT | NVIDIA TensorRT Software License Agreement (SLA) | https://docs.nvidia.com/deeplearning/tensorrt/sla/index.html |
| FFmpeg (shared library build) | LGPL-2.1-or-later | https://ffmpeg.org/legal.html |
| PyAV (`av`) | BSD-3-Clause | https://github.com/PyAV-Org/PyAV |
| Ubuntu / Debian OS packages | Various open-source licenses (GPL, LGPL, MIT, BSD, Apache-2.0, PSF-2.0, etc.) | https://ubuntu.com/legal/intellectual-property-policy |
| Base Python packages (FastAPI, Uvicorn, Pydantic, NumPy, Pillow, Requests) | MIT / BSD-3-Clause / MIT-CMU / Apache-2.0 | See upstream package metadata |

Detailed per-package copyright and license notices for OS packages are included inside the container image under `/usr/share/doc/*/copyright`. See also [`phystack/cuda-base` `THIRD_PARTY_NOTICES.md`](https://github.com/phystack/cuda-base/blob/main/THIRD_PARTY_NOTICES.md).
