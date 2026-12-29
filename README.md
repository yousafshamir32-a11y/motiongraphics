# Motion Graphics

Narration-matched explainer video for a plug-in solar panel system.

## Deliverables

- `motion-graphics.mp4`: 720×1280 H.264 video with AAC audio
- `audio.mp3`: original source audio
- `script.json`: 29 timed scenes with titles, illustrations, captions, and word timings

## Rebuild

```bash
python3 -m pip install -r requirements.txt
python3 render.py audio.mp3 motion-graphics.mp4
```

Edit `script.json` to change scene timing, titles, illustrations, or captions. Each spoken section has a topic-specific explainer illustration, and the caption highlights the word currently being spoken. Use `--stills-only --stills previews` to render one preview frame per scene without encoding the full video.
