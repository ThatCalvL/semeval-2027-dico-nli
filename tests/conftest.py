import os

# Tests run on the CPU, so they never compete with a training run for GPU memory.
# An empty value would not hide the GPU on Windows.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")  # tiny models run faster on few threads
