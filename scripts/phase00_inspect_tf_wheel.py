"""Inspect a transformers wheel for Qwen3.5 support without installing it.

Reads the wheel as a zip archive; nothing is imported or executed from it.
Usage (run with -I, after `pip download transformers==5.25.1 --no-deps --only-binary=:all: -d <dir>`):
    <python> -I scripts/phase00_inspect_tf_wheel.py <dir>/transformers-5.25.1-py3-none-any.whl
"""

import sys
import zipfile

wheel = sys.argv[1]
z = zipfile.ZipFile(wheel)
names = z.namelist()
print("qwen3_5 package files:", sum(1 for n in names if "/models/qwen3_5/" in n))
auto = z.read("transformers/models/auto/modeling_auto.py").decode("utf8", "replace")
print("Qwen3_5ForConditionalGeneration in modeling_auto:", "Qwen3_5ForConditionalGeneration" in auto)
print("qwen3_5 model_type in modeling_auto:", '"qwen3_5"' in auto)
img = z.read("transformers/models/auto/image_processing_auto.py").decode("utf8", "replace")
print("qwen3_5 image processor mapping:", '"qwen3_5"' in img)
