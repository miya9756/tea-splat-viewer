# TEA splat viewer

A browser player for dynamic 3D Gaussian scenes stored as `.tgs` files by the
[Trajectory Encoder Agent](https://github.com/miya9756/trajectory-encoder-agent) (TEA), scope `splats`. It is a static
page with no build step and no dependencies: WebGL2 for the splats, Web Workers for decoding and depth sorting, and its
own Zstandard decoder. The [gallery on Hugging Face](https://huggingface.co/spaces/Misong9756/trajectory-encoder-agent-viewer)
plays 32 scenes with it.

## What a `.tgs` file holds

- **Once:** the appearance of every Gaussian (log-scale and colour codebooks, 8-bit opacity, a palette of the higher
  spherical-harmonic coefficients), the Gaussians that do not move, and the row order.
- **Per block of frames:** a TEA tiled field for the positions, one for the rotation vectors, one for the scales when
  the Gaussians change size and one for the base colour (the SH DC) when their colour changes, all of the moving
  Gaussians only. A file with a base-colour field holds the higher SH coefficients still.

Every sample is within the bound the file was encoded with. The viewer decodes it bit for bit as TEA's own decoder
does; `tests/` checks that.

## Playing a file

Serve the repository and the files over HTTP. Any static server that answers range requests works; one is included:

```bash
node tools/serve.mjs --port 8780 --mount scenes=/path/to/tgs/files
```

Then open `http://127.0.0.1:8780/?src=scenes/scene.tgs`. The page fetches the index first, then each part by a range
request, and checks each part's SHA-256. A server that ignores range requests sends the whole file once.

Playback keeps two blocks decoded ahead. Each of the decode workers holds every K-th tile of a block, decodes its
tiles once, then forms frames on demand; frame requests go ahead of tile work. A sort worker orders the splats by depth
for each frame and view.

| Parameter | Meaning |
| --- | --- |
| `src` | the `.tgs` file (required) |
| `name` | the title shown (default: the file name) |
| `bg` | background colour, e.g. `white`, `000000` |
| `up` | the up axis for framing: `z` (default), `-z`, `y`, `-y`, `x`, `-x` |
| `eye`, `target`, `up`, `fov` | an opening view: `eye=x,y,z&target=x,y,z&up=x,y,z&fov=degrees` (vertical) |
| `workers` | the number of decode workers |
| `autoplay=0` | open paused |
| `stats=1` | show playback statistics |
| `drop`, `keep`, `maxscale` | a preview filter that hides Gaussians: `drop=x0,y0,z0,x1,y1,z1` (repeatable) hides static Gaussians inside a box, `keep=...` hides static Gaussians outside one, `maxscale=s` hides any Gaussian larger than `s`; for choosing a pruning rule before encoding |
| `tracks=1` | show trajectories from the start (see below) |
| `trail` | a trajectory's length in frames, from 2 to `all` (the whole sequence); default 30 |
| `trackcount` | how many moving Gaussians to follow (default 4096; fewer for a long sequence, so that the history stays under 48 MB) |
| `minmove` | the least movement drawn, in multiples of the file's position bound (default 16) |
| `patch` | a JSON file `{rows, log_scale, dc}` of exact appearance values for some rows; `teaViewer.player.setPatch(true)` shows them in place of the coded ones, `setPatch(false)` returns to the file's. For judging whether an appearance error is visible |

Keys: space plays or pauses, the arrow keys step one frame, `h` returns to the opening view, `i` shows the statistics,
`t` shows or hides the trajectories.
Drag to orbit, right-drag or shift-drag to pan, scroll to zoom. `window.teaViewer.stats()` returns frame rate, frame
times, decode times per block and stalls. `teaViewer.player.capture()` draws the current frame and returns its pixels.

## Trajectories

The *tracks* button draws the path of a sample of the moving Gaussians over the last N frames, N set by the slider
beside it from 2 frames to the whole sequence. The sample is spread evenly over the moving Gaussians in the file's
spatial order, among those at least 30% opaque, and coloured by that order, so that neighbouring Gaussians share a hue.
A Gaussian whose positions over the trail's blocks span less than `minmove` times the file's position bound is not
drawn, which leaves out the many that only tremble. A trail fades towards its oldest frame and does not wrap from the
last frame to the first.

Positions are the decoded ones, the same samples the splats are drawn at. Frames come from playback as they are formed;
frames playback has not formed (after a jump, or a trail longer than what has played) are decoded by a separate track
worker from the position field alone, a block at a time, nearest to the current frame first. A long trail is drawn every
few frames, so that all trails together have at most 480,000 points.

## One page for hosts that check the referrer

```bash
node tools/bundle.mjs            # writes dist/viewer.html
```

writes the viewer as one HTML file, every module inlined and the workers started from blob URLs, so that it requests
nothing but the `.tgs` file. A private Hugging Face Space admits a request only when the referring page's URL carries its
`__sign` token; it would refuse the separate modules, whose requests refer to a module's URL. Link to the page with the
token appended (`viewer.html?src=...&__sign=...`), and keep the `.tgs` files below the page's folder.

## Tests

```bash
node --test tests/*.test.mjs
```

The fixtures in `tests/fixtures` are written by TEA (`TEA_DIR=/path/to/tea python tools/make_fixtures.py`): three small
scenes, one with a scale field and one with a base-colour field, with the SHA-256 of every block field and static field TEA decodes, and its
appearance. TEA in turn runs this viewer's tile decoder in its own tests when `TEA_SPLAT_VIEWER_DIR` points here.

## Licence

Apache License 2.0; see [LICENSE](LICENSE). The rendering follows the published 3D Gaussian splatting method; no code
is taken from other viewers.
