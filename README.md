# tensorflow-builds
Tensorflow building information and binaries for selected platforms. 

**Note**: These binaries are provided as is. They may not work on your systems as they are highly customized during compilation.

**Use at your own risk**. No warranty or guarantee is provided.

# Compilation

## Pre-requisites: Docker builds
Linux distributions may come with outdated version of compilers and libraries that are not compatible with the most recent version of TF. The easiest way to compile it is to use docker. Run this command to get a docker image on a bash, from where you can then proceed with the regular compilation:

```
docker run --rm -it --entrypoint bash tensorflow/build:2.17-python3.10
```

Choose the image you need from here: https://hub.docker.com/r/tensorflow/build/tags

You can transfer the binaries from the docker image from your host using:
```
docker cp <containerId>:/tensorflow/bazel-bin/tensorflow/tools/pip_package/wheel_house /host/path/target`
```

where the `<containerID>` may be found, while the container is running, with:
```
docker ps -a
```

Once completed, you can purge all docker images with:
```
docker system prune -a
```

Alternatively, you can install `openssh-client` to enable `scp` and therefore transfer from the docker image to the host:
```
sudo apt update; sudo apt install openssh-client
cp bazel-bin/tensorflow/tools/pip_package/wheel_house/* user@host.com
```

## Pre-requisites: Native builds

These packages were compiled using standard tensorflow [compilation guidelines](https://www.tensorflow.org/install/install_sources). 

Prerequiresites and installed packages:
```
sudo apt install libstdc++-12-dev:amd64 python3-pip python3-wheel python3-requests patchelf python-is-python3 lld
sudo pip3 install pip numpy packaging opt_einsum grpcio flatbuffers
sudo pip3 install keras_preprocessing --no-deps
```
Get `tensorflow` source and desired version:
```
git clone https://github.com/tensorflow/tensorflow
cd tensorflow
git checkout v2.17.0
```

## Configure

```
./configure
```

If GPU support is enabled (via CUDA), do not specify any local or remote path/version, just press ENTER. 
When asked for the Nvidia Compatibility, check the relevant one for your GPU based on this list:
[https://developer.nvidia.com/cuda/gpus](https://developer.nvidia.com/cuda/gpus)

### Compilation Flags and optimization
During compilations, additional can be added when asked, and will be included through the flag `--config=opt`. 
For Intel/AMD amd64 (x86-64):

```
-Wno-sign-compare -Wno-error=unused-command-line-argument -Wno-gnu-offsetof-extensions -O3 -march=native
```

For Apple arm64 M-series (for example M4):
```
-Wno-sign-compare -Wno-error=unused-command-line-argument -Wno-gnu-offsetof-extensions -O3 -mcpu=apple-m4 
```

Before you continue with the compilation, make sure the build is set for `release` not as a snapshot. In `.bazelrc` check that you have:
```
common --repo_env=ML_WHEEL_TYPE="release"
```

## Compilation (Tensorflow 2.18.0 or newer)
CPU-based system, Python 3.12
```
export TF_PYTHON_VERSION=3.12; bazel build --config=opt --repo_env=WHEEL_NAME=tensorflow   --repository_cache=$HOME/.cache/bazel_repo_cache   --experimental_repository_downloader_retries=5   --http_timeout_scaling=3.0   //tensorflow/tools/pip_package:wheel
```

For MacOS, to assure the minimum version of MacOS is listed in the final wheel package, add the following:
```
--macos_minimum_os=15.0 --action_env MACOSX_DEPLOYMENT_TARGET=15.0 --repo_env MACOSX_DEPLOYMENT_TARGET=15.0
```
    
GPU-based system, Python 3.12
```
export TF_PYTHON_VERSION=3.12; bazel build --config=opt --config=cuda_wheel --config=nonccl   --repo_env=WHEEL_NAME=tensorflow   --repository_cache=$HOME/.cache/bazel_repo_cache   --experimental_repository_downloader_retries=5   --http_timeout_scaling=3.0   //tensorflow/tools/pip_package:wheel
```    
Wheel packages will be located here:
```
/tensorflow/bazel-bin/tensorflow/tools/pip_package/wheel_house
```
To install (no cuda-libraries):
```
sudo pip3 install --upgrade /path-to-wheel/tensorflow.whl
```
To install (with cuda libraries):
```
sudo pip3 install --upgrade /path-to-wheel/tensorflow.whl[and-cuda]
```

## Compilation (Tensorflow 2.17.0 or older)
CPU-based system: 
```
bazel build --config=opt //tensorflow/tools/pip_package:build_pip_package
```
GPU-based system, Python 3.12
```
export TF_PYTHON_VERSION=3.12; bazel build --config=opt --config=cuda //tensorflow/tools/pip_package:wheel --repo_env=WHEEL_NAME=tensorflow
```    
GPU-based system
```
bazel build --config=opt --config=cuda //tensorflow/tools/pip_package:build_pip_package
```

To create a wheel package, issue the following command. 
```
bazel-bin/tensorflow/tools/pip_package/build_pip_package /tmp/tensorflow_pkg
```

# Build with local GPU binaries
It is recommended to use hermetic NVidia binaries. These are installed with `pip` via the extra tag `[and-cuda].`
If you want to compile against local Nvidia binaries in your systems, the suggested dependencies for TF 2.21.x or higher are:
- CUDA Toolkit 12.9.1
- cuDNN 9.10.2
[You may need to activate NVidia develoepr repos](https://developer.nvidia.com/cuda-toolkit)
To compile with the correct libraries, you need binaries from NVidia and these following commands:
```
sudo apt-get install tensorrt libnccl2 libnccl-dev, tensorrt
cd /usr/local/cuda-12.5
sudo ln -s /usr/include/nccl.h include
sudo mkdir lib
sudo ln -s /usr/lib/x86_64-linux-gnu/libnccl.so.2 lib
```

# Additional Optimization flags
You can check the CPU optimization flags supported by your CP by running:
```
# Linux
cat /proc/cpuinfo | grep flags

# macOS
sysctl -a | grep "machdep.cpu.*features:"
```
You can selectively target some of the flags that may be available:
```
-mavx -mavx2 -mfma -msse4.2
-msse3 -msse4.1 -msse4.2 -mavx -mavx2 -mfma
-mavx512f -mavx512vnni
```

# Binaries:
https://www.dropbox.com/sh/f40eb6xsioj74il/AADHVj0hDxxo0yyv43Myvg65a?dl=0

# Supported platforms:
 Currently supported platforms (TensorFlow v2.21.0)
- MacOS - 15.0, no GPU, Python 3.12 (tensorflow 2.19.0)
- MacOS - 27.0, no GPU, Python 3.14 (tensorflow 2.22.0)
- Linux x86-64:
  - Ubuntu 24.04, no GPU, Python 3.12
  - Ubuntu 24.04, CUDA 12.9.1, cudnn 9.10.2, Python3.12
  - Ubuntu 26.04, CUDA 12.9.1, cudnn 9.10.2, Python3.14
  
## Benchmarking:
There are several benchmarking options. One derived from [here](https://github.com/tobigithub/tensorflow-deep-learning/wiki/tf-benchmarks) is provided. To run:

    ```
    python3 benchmark.py  
    ```

## Known Issues:
1. When compiling for Nvidia Blackwell GPUs (compute capabilities: 12.0) on Ubuntu 26.04 the ./configure script may fail to register it. You can force it (for tensorflow 2.21) by running: 

  ```
  nohup bazel build --config=opt --config=cuda_wheel --config=nonccl \
  --repo_env=WHEEL_NAME=tensorflow \
  --repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES=sm_120,compute_120 \
  --repository_cache=$HOME/.cache/bazel_repo_cache \
  --distdir=$HOME/bazel_distdir \
  //tensorflow/tools/pip_package:wheel > tf_build2.log 2>&1 &
  ```

Furthermore, `clang 19` included in Ubuntu 26.04 does not support Blackwell (sm\_12), so you need to select `nvcc` during config.

2. When compiling for Apple Silicon (M1,M2,M3,M4,M5) on MacOS, the build process may not fully recognize the build target. Add the ``--cpu=darwin_arm64`` to the compilation command:

    ```
    export TF_PYTHON_VERSION=3.12; bazel build --config=opt //tensorflow/tools/pip_package:wheel --repo_env=WHEEL_NAME=tensorflow --cpu=darwin_arm64
    ```

3. Python 3.14 is only supported in TensorFlow 2.22.x or higher.

4. If compiling on older NVidia hardware, when running TensorFlow v2.18.0 or higher, a crash may occur becuase the system may not be able to find `libdevice`. Add the following to your `.bashrc` or `.profile`

    ```
    export XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/cuda-12.5
    ```
    
5. When compiling TensorFlow 2.19.x on Ubuntu 24.04, clang may not work. If so, In `./configure` when asked, "Do you want to use Clang to build TensorFlow?" respond NO. When prompted for the GCC host compiler path → /usr/bin/x86_64-linux-gnu-gcc-12 If gcc12 is not installed, proceed with:

   ```
   sudo apt-get install gcc-12 g++-12
   ```  

6. If compilation fails early due to: `missing LC_UUID load command```: use the following:
   ```
   export BAZEL_USE_CPP_ONLY_TOOLCHAIN=1
   ```
