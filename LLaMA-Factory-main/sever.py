import requests
import os

from sglang import assistant_begin, assistant_end
from sglang import assistant, function, gen, system, user
from sglang import image
from sglang import RuntimeEndpoint, set_default_backend
from sglang.srt.utils import load_image
from sglang.test.test_utils import is_in_ci
from sglang.utils import print_highlight, terminate_process, wait_for_server

if is_in_ci():
    from patch import launch_server_cmd
else:
    from sglang.utils import launch_server_cmd


server_process, port = launch_server_cmd(
    f"python -m sglang.launch_server --model-path {model_path} --host 0.0.0.0 --port 8001 --tp 8 --mem-fraction-static 0.7"
)

wait_for_server(f"http://localhost:{port}")
print(f"Server started on http://localhost:{port}")