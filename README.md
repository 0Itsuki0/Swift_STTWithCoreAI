# Swift: Speech To Text With CoreAI Framework

A demo of using the CoreAI framework (OS 27+) for on-device Speech to text.

For more details, please refer to my blog
[Swift: Dive into On-Device STT With CoreAI (Whisper)](https://medium.com/@itsuki.enjoy/swift-dive-into-on-device-stt-with-coreai-whisper-734d35f3388b)

# Set up

To be able to run the demo, we will first need to add a `.aimode` to the
[`Model`](./STTWithCoreAI/Model/) folder.

To create the `aimodel` file,

1. Install `uv` and download the `coreai-model` repo provided by Apple

```bash
brew install uv
git clone https://github.com/apple/coreai-models.git
cd coreai-models
```

2. Export model by running model's Standalone Export Scripts

```bash
uv run models/whisper/export.py
```

3. This should give us a `whisper-large-v3-turbo_float32.aimodel` under the
   `export` folder within the `coreai-models` directory . Copy that to the
   [`Model`](./STTWithCoreAI/Model/) folder.

![](./demo.png)
