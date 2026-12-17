# Example clips

Each `*.json` here becomes an example on the leaderboard page: the reference transcript and what every model
wrote for the same clip, with substitutions, insertions and deletions marked. Make one with `site/make_sample.py`.

```json
{
  "title": "שיחה בפודקאסט",
  "dataset": "ivrit_ai_eval_d1",
  "clip_id": 17,
  "audio": "eval-d1-17.opus",
  "audio_license": "Why this clip may be shared, shown under the player",
  "reference": "...",
  "outputs": [{"model": "scribe_v3", "run": "elevenlabs-scribe_v3", "name": "ElevenLabs Scribe v3", "category": "commercial", "text": "..."}]
}
```

- Outputs are matched to table rows by `run`. Older reruns and models marked `superseded` in `results/models.yaml` are
  not shown. Five models are shown first, by rank and not by how they did on the clip; the rest are behind a button.
- Choose a clip whose median WER is close to the set's. If most models make the same "error", the reference is probably
  wrong: pick another clip. Avoid names and personal details.
- `audio` is optional: a file in this folder or an `https://` URL. With audio, `audio_license` is required.
- Keep audio short and compressed (opus or mp3, under 1 MB): GitHub Pages serves the whole site from the repo.
- Check the dataset's license first. `ivrit-ai/eval-d1` and `ivrit-ai/eval-whatsapp` are gated on the Hub.
