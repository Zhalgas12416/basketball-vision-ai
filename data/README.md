# Day 1 · Recording notes

## Choose a stable view

Use the interval from 7.0 s to 17.0 s of recording 2. The opening player controls have disappeared and the court lines appear stable in sampled frames. Recording 3 includes a change of view and a pan, so it will be useful for testing camera motion later.

Times refer to the screen recording. The overlaid game clock can stop while the video continues. The files report 60 frames/s, but a screen capture can repeat frames.

## Extract the reference

Place the original `training recording 2.mov` in `data/raw_clips/`. Run this from the repository root with an empty target path.

```sh
ffmpeg -n -ss 7.000 -i "data/raw_clips/training recording 2.mov" -map 0:v:0 -map_metadata -1 -frames:v 1 -pix_fmt rgb24 data/reference/court_02_7s.png
```

- `-n` prevents accidental overwrites. `-ss 7.000` seeks to the reference time.
- `-map 0:v:0` selects the first video stream. `-map_metadata -1` drops source metadata.
- `-frames:v 1` writes one frame. `-pix_fmt rgb24` gives three 8-bit colour channels per pixel.

## Coordinate check

The PNG is 2880 pixels wide and 1800 high. Keep the black bars and full canvas while marking points. Cropping would move the origin and resizing would change the coordinate scale.

The top-left pixel is `(u, v) = (0, 0)`. The coordinate `u` increases to the right and `v` increases downwards. An RGB array uses the order `(height, width, channels) = (1800, 2880, 3)`. The pixel at `(u, v)` is the three-value vector `image[v, u, :]`.

Use visible line intersections on the floor. The hoop, the scoreboard overlay and the black bars do not lie on the court plane. Confirm the real court measurements before reporting distances in metres.

Check that the local media stays out of the commit.

```sh
git check-ignore "data/raw_clips/training recording 2.mov" data/reference/court_02_7s.png
git status --short
```
