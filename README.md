# Phineas TTS

A text-to-speech model built by Martin Wangutusi on Llama 3.2-1B. The language model predicts speech tokens, and SpeechTokenizer turns them into audio.

**Built with Llama.**

## Samples

| Text | Audio |
|---|---|
| "I'm Phineas, designed by Martin. I am here to bring your text to life, with a voice that actually sounds like it's from this decade." | [Listen](samples/Sample_2.wav) |
| "This is a test voice." | [Listen](samples/This_is_a_test_voice.wav) |

## How it works

1. Text goes into the model, which generates speech tokens.
2. Each audio frame is 4 tokens, one per codebook (CB0 to CB3), interleaved.
3. SpeechTokenizer decodes the frames into a waveform.

## Training approach

- **Stage 1:** learn CB0, which mostly carries the speech content.
- **Stage 2:** add CB1 to CB3 for finer sound detail, using LoRA adapters.
- **Voice adaptation:** LoRA fine-tuning for individual voices.

I wrote manual PyTorch training loops, which worked better for me than a high-level trainer. Training code and weights are not included.

## Run it

```bash
pip install -r requirements.txt
python infer.py path/to/model "Hi there, my name is Phineas."
```

You need the model weights, which are not in this repository.

## Limitations

- Trained on English speech.
- Quality on long text, numbers and unusual names has not been formally evaluated.

## Credits

- [Llama 3.2](https://www.llama.com/) by Meta
- [SpeechTokenizer](https://github.com/ZhangXInFD/SpeechTokenizer)
- [LibriTTS](https://www.openslr.org/60/) (CC BY 4.0)
- Expressive anime speech data
- Related work: [Orpheus TTS](https://github.com/canopyai/Orpheus-TTS), VALL-E
