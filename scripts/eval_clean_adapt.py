#!/usr/bin/env python3
"""Evaluate clean-fine-tuned 7m clones from clean long references."""
import argparse, json, soundfile as sf, torch
from pathlib import Path
from pocket_tts import TTSModel
R=Path('/home/siva/tamil tts/paradee_voice')
TEXT="The river remembered every name, even after the city lights went out."
RIDS=['warm_woman','sg_auntie','old_storyteller','newsreader','haughty']
ap=argparse.ArgumentParser(); ap.add_argument('--model', default='clean_s250'); ap.add_argument('--config', default='local_pocket_weights/clean_s250/config.yaml'); ap.add_argument('--out', default='results/clean_eval'); a=ap.parse_args()
out=R/a.out; out.mkdir(parents=True,exist_ok=True)
m=TTSModel.load_model(config=str(R/a.config)) if a.config else TTSModel.load_model(language=a.model)
for rid in RIDS:
    ref=R/f'results/breeze/long/long_{rid}.wav'; st=m.get_state_for_audio_prompt(str(ref)); torch.manual_seed(42)
    x=m.generate_audio(st,TEXT,copy_state=True).detach().cpu().numpy().squeeze(); sf.write(out/f'{a.model}__{rid}.wav',x,24000); print(a.model,rid,round(len(x)/24000,2),'s',flush=True)
print('done')
