#!/usr/bin/env python3
"""Compare our 7m-LCV stock Mimi decoder vs fdemelo/pocket-tts-fastdec-7m."""
import time, torch, soundfile as sf
from pathlib import Path
from pocket_tts import TTSModel
from pocket_tts_fastdec import attach_fast_decoder
R = Path('/home/siva/tamil tts/paradee_voice'); out = R / 'results/fastdec'; out.mkdir(parents=True, exist_ok=True)
refs = [('news', R/'results/breeze/long/long_newsreader.wav'), ('old', R/'results/breeze/long/long_old_storyteller.wav'), ('sg', R/'results/breeze/long/long_sg_auntie.wav'), ('user', R/'samples/user_voice/reference_15p15s_concat.wav')]
text = "The river remembered every name, even after the city lights went out."
def n(x): return sum(p.numel() for p in x.parameters())
m = TTSModel.load_model(config=str(R/'local_pocket_weights/ours7m_s250/config.yaml'))
for name, ref in refs:
    st = m.get_state_for_audio_prompt(str(ref)); torch.manual_seed(42)
    a = m.generate_audio(st, text, copy_state=True).detach().cpu().numpy().squeeze(); sf.write(out/f'stock_{name}.wav', a, 24000)
m2 = TTSModel.load_model(config=str(R/'local_pocket_weights/ours7m_s250/config.yaml'))
attach_fast_decoder(m2, 'fdemelo/pocket-tts-fastdec-7m')
print('params', n(m), '->', n(m2))
for name, ref in refs:
    st = m2.get_state_for_audio_prompt(str(ref)); torch.manual_seed(42)
    a = m2.generate_audio(st, text, copy_state=True).detach().cpu().numpy().squeeze(); sf.write(out/f'fast_{name}.wav', a, 24000)
print('done')
