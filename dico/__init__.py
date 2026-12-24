import os

# Set before any model library loads. Do not download and run optional speed-up code from the
# model hub, and do not send a hub access token: every model used here is public.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
