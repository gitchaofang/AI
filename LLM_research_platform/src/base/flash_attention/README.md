1. compile:
pip install --no-build-isolation .
2. test 
python test/flash_attention_test.py
3. test with nsight system 
nsys profile --trace=cuda,nvtx,osrt -o my_profile python flash_attn.py 
