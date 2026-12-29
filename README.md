# Motion Graphics

Audio-reactive vertical motion graphics generated from the supplied MP3.

## Deliverables

- `motion-graphics.mp4`: 720×1280 H.264 video with AAC audio
- `audio.mp3`: original source audio

## Rebuild

```bash
python3 -m pip install -r requirements.txt
python3 render.py audio.mp3 motion-graphics.mp4
```

Edit `TITLE`, `TAGLINE`, and `SUBTITLE` in `render.py` to change the on-screen text. Use `--stills-only --stills previews` to render preview frames without encoding the full video.
