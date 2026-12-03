# The Relativistic Galaxy

*What would the Andromeda Galaxy look like if it flew past us at 96% of the speed of light?*

A computational thought experiment from the **Thursday Evening Group (TEG)**. Two interactive demonstrations work out
the picture a camera would record, in two completely different ways, and agree pixel for pixel:

| | Calculated in | The physics |
| --- | --- | --- |
| **Relativistic Galaxy: Latency Method** | the observer's (the camera's) rest frame | the galaxy is transformed into our frame, where it is Lorentz contracted; every star's light is followed from the moment it set out (latency, the light-travel delay); the Doppler shift sets each star's colour and brightness |
| **Relativistic Galaxy: Aberration Method** | the galaxy's rest frame, then transformed to the camera's | the stars stand still; the light is transformed into the camera's rest frame: aberration changes its direction, the Doppler shift its colour and brightness |

The galaxy is a synthetic Andromeda of a million point sources (bulge, disc, spiral arms, a ring, the halo, globular
clusters and the satellites M32 and NGC 205), each a blackbody at its own temperature.

## Try it

- Latency Method: https://thursday-evening-group.github.io/relativistic-galaxy/latency-method/
- Aberration Method: https://thursday-evening-group.github.io/relativistic-galaxy/aberration-method/
- Write-ups (with the mathematics): [Latency Method](docs/writeups/relativistic-galaxy-latency-method.pdf) ·
  [Aberration Method](docs/writeups/relativistic-galaxy-aberration-method.pdf)
- The video: in production (its script is in `video/script.md`)

Each demo is a single self-contained HTML file using WebGL 2; open it in any recent browser, online or straight from
`docs/`. The companion project, *The Relativistic Star*, is at
https://github.com/thursday-evening-group/relativistic-star.

## What is where

| Folder | Contents |
| --- | --- |
| `docs/` | The website (GitHub Pages): the two demos, the write-ups as PDFs and a project page. |
| `latency-method/` | `relativistic_galaxy_flyby.py`, the Python reference version of the Latency Method (numpy and matplotlib), and `galaxy_model.py`, the synthetic Andromeda, identical point for point to the browser's. `analysis/` holds the observer-frame reference code and the scripts that made the write-up's figures. |
| `aberration-method/analysis/` | Galaxy-frame reference code (`relgal_core.py`), its cross-check and figure scripts. |
| `writeups/` | LaTeX sources and figures of the two write-ups (`latexmk -pdf`). |
| `crosschecks/` | Scripts that compare the two methods: star by star in double precision, telescope and 3D pictures (Python against the web pages, in headless Chrome), the fly-through, single-precision accuracy, the gridded ball. `test_pages/` holds the instrumented copies of the web pages they drive. Results go to `crosschecks/out/`. |
| `video/` | The video's toolkit and one script per scene (`scene01.py` … `scene10.py`), with `script.md`, the narration and on-screen plan. |

## Running the Python demo

```
python3 -m pip install numpy matplotlib
cd latency-method
python3 relativistic_galaxy_flyby.py                      # interactive window
python3 relativistic_galaxy_flyby.py --preset "Penrose-Terrell" --save frame.png
```

`--stars 1000000` draws every star (slower; the default is 10 000); `--help` lists the options. The analysis and
figure scripts read `galaxy_snapshot.npz`, a copy of the browser's galaxy that is not kept in the repository;
`galaxy_model.py` rebuilds the same galaxy.

## Rendering the video

The scenes need Python 3 with numpy, scipy, pillow and matplotlib, `ffmpeg`, and the Inter typeface (SIL Open Font
Licence, https://rsms.me/inter/; set `INTER_FONT_DIR` if it is not in `/usr/share/fonts/opentype/inter/`).

```
cd video
python3 make_assets.py galaxy                  # pictures for scene 1
python3 make_assets.py star RelativisticStar_scene04.mp4   # the clip from the star video, for scene 1
python3 browser_capture.py                     # the browser footage for scene 10 (needs playwright and Chrome)
python3 scene06.py stills 30 60                # still frames, into out/
python3 scene06.py out/scene06.mp4             # a whole scene
```

Without a recording, cues are timed from the script at an estimated pace; once `audio/final_clean/sceneN.wav` and
`audio/timings/sceneN.json` exist, every cue follows the recorded words.

## Licence

The code is under the MIT licence (`LICENSE`). The write-ups, script, figures and other documentation are under
Creative Commons Attribution 4.0 (`LICENSE-docs.md`).

## Credits

Peter Cramer and the Thursday Evening Group. Developed with the help of Claude, Anthropic's AI model.
The Penrose–Terrell effect: R. Penrose, *Proc. Camb. Phil. Soc.* 55, 137 (1959); J. Terrell, *Phys. Rev.* 116, 1041 (1959).
