"""Phineas TTS inference.  Usage: python infer.py MODEL_DIR "Text to speak" [out.wav]"""
import sys
import torch
import soundfile as sf
from huggingface_hub import hf_hub_download
from speechtokenizer import SpeechTokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

SOS, EOS, SOH, EOH, SOAI, PAD = 128257, 128258, 128259, 128260, 128261, 128263
AUDIO_OFFSET, BOOK_SIZE, BOOKS = 128266, 1024, 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_codec():
    files = [hf_hub_download("fnlp/SpeechTokenizer", f"speechtokenizer_hubert_avg/{name}")
             for name in ("config.json", "SpeechTokenizer.pt")]
    codec = SpeechTokenizer.load_from_checkpoint(*files)
    # cuDNN off while moving the codec's LSTM to the GPU
    torch.backends.cudnn.enabled = False
    codec = codec.to(DEVICE)
    torch.backends.cudnn.enabled = True
    return codec.eval()


def load_model(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(DEVICE).eval()
    return tokenizer, model


@torch.inference_mode()
def generate_tokens(tokenizer, model, text):
    text_ids = tokenizer(text, add_special_tokens=False).input_ids
    ids = torch.tensor([[SOH, *text_ids, EOH, SOAI, SOS]], device=DEVICE)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=2000,
                         do_sample=True, temperature=0.6, top_p=0.95,
                         repetition_penalty=1.1, eos_token_id=EOS, pad_token_id=PAD)
    return out[0, ids.shape[1]:].tolist()


def to_codes(tokens):
    """Turn interleaved tokens into a (codebooks, 1, frames) tensor."""
    audio = [t - AUDIO_OFFSET for t in tokens
             if AUDIO_OFFSET <= t < AUDIO_OFFSET + BOOKS * BOOK_SIZE]
    frames = len(audio) // BOOKS
    if frames == 0:
        raise ValueError("No complete audio frame was generated")
    codes = torch.tensor(audio[:frames * BOOKS]).view(frames, BOOKS).T
    codes = codes - torch.arange(BOOKS).unsqueeze(1) * BOOK_SIZE
    wrong = int(((codes < 0) | (codes >= BOOK_SIZE)).sum())
    if wrong:
        print(f"Warning: {wrong} tokens landed in the wrong codebook slot")
    return codes.clamp(0, BOOK_SIZE - 1).unsqueeze(1).to(DEVICE)


@torch.inference_mode()
def speak(text, tokenizer, model, codec, path="output.wav"):
    wav = codec.decode(to_codes(generate_tokens(tokenizer, model, text))).squeeze().cpu().numpy()
    sf.write(path, wav / max(abs(wav).max(), 1e-8), codec.sample_rate)
    print(f"Saved {path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tokenizer, model = load_model(sys.argv[1])
    speak(sys.argv[2], tokenizer, model, load_codec(), *sys.argv[3:4])
