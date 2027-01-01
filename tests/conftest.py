import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # tests never touch the GPU

import pytest  # noqa: E402
import torch  # noqa: E402


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)
