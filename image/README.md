# Extend a Dorbit base image

The Dorbit base already includes Python, the GPU stack, the job account and SSH. For a ready-to-run PyTorch example with no Dockerfile, see the [SDK guide](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md). Follow the steps below only for custom packages.

## 1. Choose a public base

| Use case | Docker Hub image |
|---|---|
| General training on PyTorch 2.8.0 and CUDA 12.8 | `dorbitai/run-base:pytorch-2.8.0-cu128-r2` |
| PyTorch with EGL and OSMesa for projects that install their own MuJoCo version | `dorbitai/run-base:pytorch-2.8.0-cu128-render-r1` |
| MuJoCo 4.2.0, MuJoCo Warp 4.2.0, Warp 1.20.1 and headless rendering | `dorbitai/run-base:mujoco-4.2.0-cu128-render-r1` |
| Physics training with MuJoCo 4.2.0, MuJoCo Warp 4.2.0 and Warp 1.20.1 | `dorbitai/run-base:mujoco-4.2.0-cu128-r2` |

The [image list](https://hub.docker.com/r/dorbitai/run-base/tags) also includes `dorbitai/run-base:guard-sm120-cu128-r2` for the optional Guard benchmark. Set `BASE` to that tag if you plan to run `pilot.py` in step 4. Its precompiled kernels target the example on RTX 5090. Your own project can skip step 4 entirely.

### Render without a display

The remote example rents a GPU. Its OSMesa check uses the CPU and verifies a single frame. Both render images add `libegl1`, `libgl1`, `libopengl0`, `libosmesa6` and Mesa drivers. The MuJoCo render image also includes Python OpenGL bindings. You can use it directly without building a Dockerfile. Use `MUJOCO_GL=osmesa` for CPU rendering. Try `egl` when the host exposes a suitable EGL device. EGL alone does not guarantee GPU acceleration.

From the repository root, verify a frame locally using Docker on Linux/amd64 or with amd64 emulation. This test uses synthetic geometry. It needs no GPU.

```bash
docker run --rm -i --platform linux/amd64 --network none --user tenant \
  -e MUJOCO_GL=osmesa --entrypoint /opt/conda/bin/python3 \
  dorbitai/run-base:mujoco-4.2.0-cu128-render-r1 - < image/render.py
```

Managed commands can start with a clean environment. The explicit Python path below loads the bundled simulation libraries even when SSH omits the image environment. Start with a free preview. Use the [dev access instructions](../README.md#configure-dev-access) to set the key.

```python
from pathlib import Path
import os
from dorbit import Client

runs = Client("https://dev.dorbit.ai/api/compute/v1", os.environ["DORBIT_API_KEY"]).runs
job = dict(
    command=["env", "PYTHONPATH=/opt/guard", "/opt/conda/bin/python3", "render.py"],
    inputs={"render.py": Path("image/render.py").read_bytes()},
    image="dorbitai/run-base:mujoco-4.2.0-cu128-render-r1",
    env={"MUJOCO_GL": "osmesa"},
    clouds=["vast"],
    models=["RTX5090_PCIE_32GB"],
    min_cpu_cores=8,
    min_ram_gib=32,
    expected_seconds=60,
    max_hourly_usd="1.00",
    max_total_usd="0.50",
)
quote = runs.preview(**job)
print(quote["choices"], quote.get("host_rejections"))
# To rent a GPU after reviewing the quote, uncomment the next two lines.
# run = runs.submit(**job)
# print(run.id, run.wait())
```

## 2. Add your packages

From the repository root, edit [image/requirements.txt](requirements.txt). For example, uncomment `einops==0.8.1`. Add OS packages in the marked section of [image/Dockerfile](Dockerfile). Keep the inherited startup user and entrypoint. The [build context](Dockerfile.dockerignore) includes the dependency list and the version check. Keep credentials and private data out of both files and the Dockerfile.

Build locally. The final step checks the core library versions. The local import check runs under the same user as your job. It does not require a GPU.

```bash
BASE=dorbitai/run-base:pytorch-2.8.0-cu128-r2  # change this for MuJoCo or the optional Guard demo
docker buildx build --platform linux/amd64 --load --build-arg DORBIT_BASE="$BASE" \
  -t training-local:dev image
docker run --rm --platform linux/amd64 --user tenant \
  --entrypoint /opt/conda/bin/python3 training-local:dev \
  -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

For your own code, choose the PyTorch or MuJoCo base above. Use the Guard base for `pilot.py`. The precompiled kernels are specific to the example. They are not a universal cache for other models or GPUs.

## 3. Publish your derived image

**Any launch candidate can pull the image and read its contents**, even if it loses. Keep credentials out of image layers. Before including private code or weights, check the [Managed Runs terms](https://dev.dorbit.ai/api/terms/managed-runs#dev) and decide whether you can share them with every candidate. A width of one still permits sequential replacements. Use a temporary, repository-scoped pull-only token. Dorbit and any host selected to stage a project can read its files.


Use **your own registry and repository**. Create the repository first and check its visibility. For a private project, set it to private before pushing. Use Docker login separately. Keep write credentials on the build machine. Do not pass them to a GPU.

Replace `your-namespace` with your registry namespace. Run from the repository root in the same shell. **This step publishes your derived image.** The build records the exact reference in `results/build.json`.

```bash
REPO=docker.io/your-namespace/training
unset REF
mkdir -p results &&
docker buildx build --platform linux/amd64 --build-arg DORBIT_BASE="$BASE" \
  --push --metadata-file results/build.json -t "${REPO}:trial-1" image &&
REF="$REPO@$(python3 -c 'import json; print(json.load(open("results/build.json"))["containerimage.digest"])')" &&
echo "$REF"
```

Save the printed reference, including the digest. Use the same reference on a retry. Only the image you pushed is accessible to the GPU. Local Docker tags are for building and testing.

## 4. Optional Guard benchmark

Only follow this step if you built from `dorbitai/run-base:guard-sm120-cu128-r2`. For the standard bases continue to step 5.

For a private image use `docker.io/your-namespace/training@sha256:<digest>` with your own repository and 64-character build digest. Set `REF` to that full reference before preview and use the same value for init and submit.

Set up the [example environment and dev API key](../README.md#setup). Check `resolved_image`, `admission_blocker`, availability and the estimate. Preview does not test a private login or start a GPU. The same image and trial use the same saved ID in this directory.

```bash
python pilot.py preview --image "$REF"
RID=$(python pilot.py init --image "$REF")
echo "$RID"
```

**Choose one of the next two commands. Each authorizes a paid Guard run capped at USD 0.80.**

For a public image:

```bash
python pilot.py submit "$RID" --image "$REF"
```

For a private image, replace the username and enter a short-lived read-only registry token at the hidden prompt:

```bash
python pilot.py submit "$RID" --image "$REF" --pull-user YOUR_REGISTRY_USERNAME
```

Registry credentials disable debug SSH. Dorbit also disables saved stdout and stderr unless you opt into redacted logs on a supported server. The GPU host can still read the image. Guard generates its own test data.

Use `python pilot.py status "$RID"` and `python pilot.py fetch "$RID"` to recover and verify results. Omit `--image` at every step for the supplied demo.

## 5. Run your own project

Use the SDK directly. Prepare the image as above, run `export REF`, and replace the local path and command with your own. This example only previews the run.

```python
import os
from dorbit import Client

runs = Client("https://dev.dorbit.ai/api/compute/v1", os.environ["DORBIT_API_KEY"]).runs
job = dict(
    runtime_image=os.environ["REF"],
    project="./training",
    command=["/opt/conda/bin/python3", "-u", "train.py"],
    outputs=["results/"],
    clouds=["vast"],
    models=["RTX5090_PCIE_32GB"],
    expected_seconds=300,
    max_hourly_usd="1.50",
    max_total_usd="0.80",
)
print(runs.preview(**job))
```

Use a saved run ID for submission and retries. For private images, supply `registry_auth` with the pull username and token at submission. See the [SDK guide](https://github.com/dorbit-ai/dorbit-sdk/blob/adb30dfbd748aba300ad39c9cfd04913d50ff3a2/MANAGED_RUNS.md). Submit changed code under a fresh run ID. Rebuild only when the environment changes.
