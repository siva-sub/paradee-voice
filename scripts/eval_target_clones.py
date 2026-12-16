#!/usr/bin/env python3
"""Generate clones for seen Breeze targets + held-out Breeze expressive design voices."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import torch, soundfile as sf
from pocket_tts import TTSModel
R=Path('/home/siva/tamil tts/paradee_voice')
TEXT="The river remembered every name, even after the city lights went out."
SEEN=[('warm_woman','samples/breeze_tts/design_en_warm_woman.wav'),('sg_auntie','samples/breeze_tts/design_en_sg_auntie.wav'),('old_storyteller','samples/breeze_tts/design_en_old_storyteller.wav'),('newsreader','samples/breeze_tts/design_en_newsreader.wav'),('haughty','samples/breeze_tts/design_en_haughty.wav')]
HELD=[('h_warm','results/breeze/expr/e_design_warm.wav'),('h_old','results/breeze/expr/e_design_old.wav'),('h_news','results/breeze/expr/e_design_news.wav'),('h_oldwoman','results/breeze/expr/e_design_oldwoman.wav'),('h_haughty','results/breeze/expr/e_design_haughty.wav'),('h_brit','results/breeze/expr/e_design_brit.wav')]
ap=argparse.ArgumentParser(); ap.add_argument('--model', default='targets_final'); ap.add_argument('--config', default='local_pocket_weights/targets_final/config.yaml'); ap.add_argument('--out', default='results/targets_eval'); ap.add_argument('--refs', default='all'); a=ap.parse_args()
out=R/a.out; out.mkdir(parents=True,exist_ok=True)
m=TTSModel.load_model(config=str(R/a.config)) if a.config else TTSModel.load_model(language=a.model)
refs=SEEN+HELD
for rid,ref in refs:
    st=m.get_state_for_audio_prompt(str(R/ref)); torch.manual_seed(42)
    x=m.generate_audio(st,TEXT,copy_state=True).detach().cpu().numpy().squeeze()
    sf.write(out/f'{a.model}__{rid}.wav',x,24000); print(a.model,rid,round(len(x)/24000,2),'s',flush=True)
print('done')
