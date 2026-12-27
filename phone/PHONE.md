# Run XDP on a phone

## 1) On Colab: convert the merged model to a small file (once)
The merged model is in `models/active/merged` (see configs/model.env) (Qwen2 architecture, supported by llama.cpp).

    !git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
    !pip install -q -r /content/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
    !python3 /content/llama.cpp/convert_hf_to_gguf.py /content/MyModel/models/active/merged \
        --outtype f16 --outfile /content/xdp-f16.gguf
    !cd /content/llama.cpp && cmake -B build -DGGML_NATIVE=OFF && cmake --build build -j --target llama-quantize
    !/content/llama.cpp/build/bin/llama-quantize /content/xdp-f16.gguf /content/xdp-q4.gguf Q4_K_M

The Q4_K_M file is roughly 0.4 GB. Download `xdp-q4.gguf` from Colab.

## 2) On the phone (Android, Termux)
    pkg install python clang cmake
    pip install llama-cpp-python            # compiles on the phone; takes several minutes
    # put xdp-q4.gguf and phone_chat.py in one folder, then:
    python3 phone_chat.py --threads 4 --ctx 1024

Android RAM: 4 GB devices should use `--ctx 1024`; 8 GB and more can use `--ctx 2048`.

## Notes
- Quantization (Q4) trades a little quality for size and speed.
- Phone speed depends on the chip; expect a few tokens per second.
- The steps above were not run here: the conversion and the Termux build must be checked on your device.
