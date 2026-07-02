FROM rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.7.1

# GPU architecture(s) to build MIGraphX for. Override at build time with
# --build-arg GPU_TARGETS=gfx942 (MI300) or a list, e.g. "gfx90a;gfx942".
ARG GPU_TARGETS=gfx90a

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake mc

WORKDIR /workspace

# For VSCode Tunnel support
RUN wget --output-document=vscode.deb "https://code.visualstudio.com/sha/download?build=stable&os=linux-deb-x64" \
    && apt-get install -y --no-install-recommends ./vscode.deb

# MIGraphX dependencies
RUN apt-get install -y --no-install-recommends \
    libmsgpack-cxx-dev pybind11-dev

# MIGraphX build
RUN git clone https://github.com/ROCm/AMDMIGraphX.git migraphx \
    && cd migraphx \
    && pip install https://github.com/RadeonOpenCompute/rbuild/archive/master.tar.gz \
    && rbuild build -d depend -B build -DGPU_TARGETS=${GPU_TARGETS} --cxx=/opt/rocm/bin/amdclang++ --cc=/opt/rocm/bin/amdclang -DMIGRAPHX_STRIP_SYMBOLS=ON \
    && cd build \
    && make install

# rocDecode build
RUN git clone https://github.com/ROCm/rocDecode.git \
    && cd rocDecode \
    && python3 rocDecode-setup.py --developer=ON \
    && mkdir build \
    && cd build \
    && cmake ../ \
    && make -j8 \
    && make install

# Rebuild MIGraphX to workaround issue with LLVM
RUN cd migraphx \
    && rbuild build -d depend -B build -DGPU_TARGETS=${GPU_TARGETS} --cxx=/opt/rocm/bin/amdclang++ --cc=/opt/rocm/bin/amdclang -DMIGRAPHX_STRIP_SYMBOLS=ON \
    && cd build \
    && make install

CMD ["/bin/bash"]

