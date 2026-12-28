# Dexinf public runtime terms and third-party components

Dexinf provides native robot inference, including DM1-Flash multi-robot serving. Its project license applies to Dexinf software. Bundled components retain their own terms and notices. [Dexinf license](../LICENSE)

## NVIDIA components

The bundled NVIDIA SDK libraries are distributed as components of the Dexinf application for use by Dexinf on NVIDIA GPUs. Use and redistribution of these libraries are subject to the applicable NVIDIA terms included in the image. Retain the NVIDIA notices and obtain SDK packages for other uses from NVIDIA under their applicable terms. The public build ships a selection of unmodified NVIDIA runtime libraries. [CUDA 12.8.1 license](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) · [NVSHMEM 3.4.5 license](../tools/docker/runtime/licenses/NVSHMEM-3.4.5-LICENSE.txt)

Dexinf, NVIDIA, and PyTorch license notices are included in the image under `/opt/dexinf/licenses/`. Ubuntu package notices are under `/usr/share/doc/`, with common license texts in `/usr/share/common-licenses/`.

## Ubuntu corresponding source

The Ubuntu package inventory identifies the OCI image index and Linux amd64 manifest. Each package's exact source version links to its upstream sources, Ubuntu packaging and patches, and signed source metadata. Publish the matching inventory link next to the image's pull instructions. [Runtime 0.1.1 image and Ubuntu inventory](licenses/runtime-0.1.1-ubuntu-sources.md) · [Ubuntu package inventory for runtime 0.1.0](licenses/runtime-0.1.0-ubuntu-sources.md)
